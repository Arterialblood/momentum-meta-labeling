"""Combinatorial purged CV (AFML Ch.7/12) for the RF meta-labeling model.

N=6 date blocks, k=2 test blocks per split -> C(6,2)=15 splits,
phi=(k/N)*C(N,k)=5 backtest paths. Paths are the 1-factorization of K6:
each path is 3 disjoint test pairs covering all 6 blocks exactly once,
each of the 15 pairs belongs to exactly one path.
Purging: drop train events whose [date, exit_date] overlaps either test
block's [min date, max exit_date]; embargo 10 days after each test block.
Configs: depth=4/leaf=50 (best AUC/log-loss group in the 2026-12-13 grid,
selected on AUC/log-loss, not on filter return) and depth=6/leaf=50 (v1)
as robustness. 300 trees, same 12 features / 29,917 events as v1.
Gross returns, no transaction costs, event-equal weighting.
"""
import itertools, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, log_loss

BASE = "workspace/goals/course-projects-and-assignments"
df = pd.read_csv(f"{BASE}/hidden_files/aml-data/aml_events_v1.csv.gz",
                 parse_dates=["date", "exit_date"])
df = df[~df.ambiguous].copy().sort_values("date").reset_index(drop=True)
df["log_rv"] = np.log(df.rv5.clip(lower=1e-12))
df["jump_share"] = (df.jump / df.rv5.clip(lower=1e-12)).clip(-2, 2)
df["log_rq"] = np.log(df.rq5.clip(lower=1e-15))
df["abs_mom"] = df.mom60.abs(); df["mom_x_side"] = df.mom60 * df.side
for c in ["stocks", "futures", "forex"]:
    df[f"is_{c}"] = (df.asset_type == c).astype(float)
FEATS = ["side","mom60","abs_mom","mom_x_side","sigma20","log_rv","jump_share",
         "semivar_asym","log_rq","is_stocks","is_futures","is_forex"]
N, K, EMBARGO = 6, 2, 10
grp = pd.qcut(df.date.rank(method="first"), N, labels=False)
df["grp"] = grp
windows = {g: (df.loc[grp == g, "date"].min(), df.loc[grp == g, "exit_date"].max())
           for g in range(N)}
print("blocks:", {g: (str(w[0].date()), str(w[1].date()),
                      int((grp == g).sum())) for g, w in windows.items()})

# 1-factorization of K6 (round-robin): 5 paths x 3 disjoint pairs
def paths_k6():
    players = list(range(N)); paths = []
    for _ in range(N - 1):
        pairs = [(players[i], players[N - 1 - i]) for i in range(N // 2)]
        paths.append([tuple(sorted(p)) for p in pairs])
        players = [players[0]] + [players[-1]] + players[1:-1]
    return paths
PATHS = paths_k6()
pair_to_path = {pair: i for i, path in enumerate(PATHS) for pair in path}
assert len(pair_to_path) == 15
print("paths:", PATHS)

def train_mask(test_groups):
    test = grp.isin(test_groups)
    keep = ~test.copy()
    for g in test_groups:
        t0, t1 = windows[g]
        overlap = (df.date <= t1) & (df.exit_date >= t0)
        embargo = (df.date > t1) & (df.date <= t1 + pd.Timedelta(days=EMBARGO))
        keep &= ~(overlap | embargo)
    return keep.values, test.values

def metrics(p, mask=None):
    d = df if mask is None else df[mask]
    pp = p if mask is None else p[mask]
    r, short = d.exit_ret.values, d.side.values < 0
    take = pp > 0.5
    return dict(n=len(d), auc=roc_auc_score(d.label, pp),
                logloss=log_loss(d.label, pp),
                base_bps=r.mean() * 1e4,
                filter_bps=(take * r).mean() * 1e4,
                exposure=take.mean(),
                short_filter_bps=(take[short] * r[short]).mean() * 1e4,
                short_taken=take[short].mean(),
                long_filter_bps=(take[~short] * r[~short]).mean() * 1e4)

for depth in [4, 6]:
    # p_path[i] = full-sample prediction vector assembled along path i
    p_path = [np.full(len(df), np.nan) for _ in range(len(PATHS))]
    split_rows = []
    for pair in itertools.combinations(range(N), K):
        tr, te = train_mask(pair)
        m = RandomForestClassifier(n_estimators=300, max_depth=depth,
            min_samples_leaf=50, max_features="sqrt", n_jobs=-1, random_state=42)
        m.fit(df.loc[tr, FEATS], df.loc[tr, "label"])
        p_te = m.predict_proba(df.loc[te, FEATS])[:, 1]
        p_path[pair_to_path[pair]][te] = p_te
        p_full = np.full(len(df), np.nan); p_full[te] = p_te
        split_rows.append(dict(depth=depth, test_groups=str(pair),
                               n_train=int(tr.sum()), **metrics(p_full, te)))
        print(depth, pair, "n_train", int(tr.sum()),
              "filter_bps", round(split_rows[-1]["filter_bps"], 2), flush=True)
    assert all(not np.isnan(p).any() for p in p_path)
    path_rows = [dict(depth=depth, path=i, pairs=str(PATHS[i]), **metrics(p))
                 for i, p in enumerate(p_path)]
    sp, pa = pd.DataFrame(split_rows), pd.DataFrame(path_rows)
    sp.to_csv(f"{BASE}/files/aml-cpcv-splits-depth{depth}-2026-12-14.csv", index=False)
    pa.to_csv(f"{BASE}/files/aml-cpcv-paths-depth{depth}-2026-12-14.csv", index=False)
    print(f"\n=== depth={depth} paths ===")
    print(pa.round(4).to_string(index=False))
    for col in ["auc", "filter_bps", "short_filter_bps", "long_filter_bps", "exposure"]:
        s = pa[col]
        print(f"{col}: mean {s.mean():.4f} sd {s.std(ddof=1):.4f} "
              f"min {s.min():.4f} max {s.max():.4f}")
    print(f"paths filter>0: {(pa.filter_bps > 0).sum()}/5, "
          f"filter>baseline({pa.base_bps.iloc[0]:.2f}): "
          f"{(pa.filter_bps > pa.base_bps).sum()}/5, "
          f"splits filter>split baseline: {(sp.filter_bps > sp.base_bps).sum()}/15, "
          f"splits filter>0: {(sp.filter_bps > 0).sum()}/15")
