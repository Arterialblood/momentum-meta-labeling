"""Small purged-CV tuning grid for RF secondary model + OOF calibration check.
Same folds/features as aml_meta_label_rf_v1.py. Selection criterion reported is
AUC/log-loss (not filter return) to avoid picking config on the outcome metric.
Note: tuning on the same folds used for OOF reporting is descriptive robustness,
not nested-CV unbiased selection; report must say so."""
import itertools, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss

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
bounds = pd.qcut(df.date.rank(method="first"), 5, labels=False)
folds = []
for k in range(5):
    test = bounds == k
    t0, t1 = df.loc[test,"date"].min(), df.loc[test,"exit_date"].max()
    train = (~test) & ~((df.date <= t1) & (df.exit_date >= t0)) \
            & ~((df.date > t1) & (df.date <= t1 + pd.Timedelta(days=10)))
    folds.append((train.values, test.values))

rows = []
for depth, leaf in itertools.product([4,6,8], [20,50,100]):
    p = np.full(len(df), np.nan)
    for tr, te in folds:
        m = RandomForestClassifier(n_estimators=300, max_depth=depth,
            min_samples_leaf=leaf, max_features="sqrt", n_jobs=-1, random_state=42)
        m.fit(df.loc[tr, FEATS], df.loc[tr, "label"])
        p[te] = m.predict_proba(df.loc[te, FEATS])[:,1]
    r = df.exit_ret.values; short = df.side.values < 0
    rows.append(dict(max_depth=depth, min_samples_leaf=leaf,
        auc=roc_auc_score(df.label, p), logloss=log_loss(df.label, p),
        brier=brier_score_loss(df.label, p),
        filter_bps=((p>0.5)*r).mean()*1e4, exposure=(p>0.5).mean(),
        short_filter_bps=((p>0.5)[short]*r[short]).mean()*1e4,
        short_taken=(p[short]>0.5).mean(),
        long_filter_bps=((p>0.5)[~short]*r[~short]).mean()*1e4))
    print(rows[-1], flush=True)
out = pd.DataFrame(rows)
out.to_csv(f"{BASE}/files/aml-rf-tuning-2026-12-13.csv", index=False)
print(out.round(4).to_string(index=False))

# Calibration of existing v1 OOF predictions (RF 500 trees, XGB)
for name in ["rf","xgb"]:
    o = pd.read_csv(f"{BASE}/hidden_files/aml-data/aml_oof_{name}_v1.csv.gz")
    o["bin"] = pd.cut(o.p, [0,.35,.45,.48,.5,.52,.55,.65,1])
    g = o.groupby("bin", observed=True).agg(n=("label","size"),
        p_mean=("p","mean"), label_rate=("label","mean"),
        ret_bps=("exit_ret", lambda s: s.mean()*1e4))
    print(f"\nCalibration {name}:\n", g.round(4).to_string())
    g.to_csv(f"{BASE}/files/aml-calibration-{name}-2026-12-13.csv")
