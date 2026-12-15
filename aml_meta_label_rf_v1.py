"""Preliminary meta-labeling RF with date-block purged CV (embargo 10d).
Compares fixed-size baseline vs p>0.5 filter vs continuous size max(0,2p-1),
for symmetric long/short and long-only subsets. No transaction costs.
Features are event-date state variables only (no leakage columns)."""
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss

BASE = "workspace/goals/course-projects-and-assignments"
df = pd.read_csv(f"{BASE}/hidden_files/aml-data/aml_events_v1.csv.gz",
                 parse_dates=["date", "exit_date"])
df = df[~df.ambiguous].copy()
df["log_rv"] = np.log(df.rv5.clip(lower=1e-12))
df["jump_share"] = (df.jump / df.rv5.clip(lower=1e-12)).clip(-2, 2)
df["log_rq"] = np.log(df.rq5.clip(lower=1e-15))
df["abs_mom"] = df.mom60.abs()
df["mom_x_side"] = df.mom60 * df.side
for c in ["stocks", "futures", "forex"]:
    df[f"is_{c}"] = (df.asset_type == c).astype(float)
FEATS = ["side", "mom60", "abs_mom", "mom_x_side", "sigma20", "log_rv",
         "jump_share", "semivar_asym", "log_rq", "is_stocks", "is_futures", "is_forex"]

def purged_oof(d, n_splits=5, embargo_days=10):
    d = d.sort_values("date").reset_index(drop=True)
    bounds = pd.qcut(d.date.rank(method="first"), n_splits, labels=False)
    p = np.full(len(d), np.nan)
    for k in range(n_splits):
        test = bounds == k
        t0, t1 = d.loc[test, "date"].min(), d.loc[test, "exit_date"].max()
        # purge: drop train events whose holding window overlaps test window;
        # embargo: drop train events starting within embargo after test end
        train = (~test) & ~((d.date <= t1) & (d.exit_date >= t0)) \
                & ~((d.date > t1) & (d.date <= t1 + pd.Timedelta(days=embargo_days)))
        m = RandomForestClassifier(n_estimators=500, max_depth=6,
                                   min_samples_leaf=50, max_features="sqrt",
                                   n_jobs=-1, random_state=42)
        m.fit(d.loc[train, FEATS], d.loc[train, "label"])
        p[test] = m.predict_proba(d.loc[test, FEATS])[:, 1]
        print(f"fold {k}: test {t0.date()}..{t1.date()} n_test={test.sum()} n_train={train.sum()}")
    d["p"] = p
    return d

def metrics(d, label):
    r = d.exit_ret.values; p = d.p.values
    out = {"subset": label, "n": len(d),
           "auc": roc_auc_score(d.label, p),
           "brier": brier_score_loss(d.label, p),
           "base_rate": d.label.mean()}
    for name, w in [("fixed", np.ones_like(r)),
                    ("filter_p50", (p > 0.5).astype(float)),
                    ("cont_size", np.maximum(0, 2 * p - 1))]:
        wr = w * r
        out[f"{name}_mean_bps"] = wr.mean() * 1e4
        out[f"{name}_mean_per_unit_bps"] = (wr.sum() / w.sum() * 1e4) if w.sum() else np.nan
        out[f"{name}_sharpe_event"] = wr.mean() / wr.std(ddof=1) if wr.std() else np.nan
        out[f"{name}_exposure"] = w.mean()
        out[f"{name}_winrate_taken"] = (r[w > 0] > 0).mean() if (w > 0).any() else np.nan
    return out

res = purged_oof(df)
res.to_csv(f"{BASE}/hidden_files/aml-data/aml_oof_rf_v1.csv.gz", index=False)
rows = [metrics(res, "all_symmetric"),
        metrics(res[res.side > 0], "long_only"),
        metrics(res[res.side < 0], "short_only")]
for t in ["stocks", "futures", "forex"]:
    rows.append(metrics(res[res.asset_type == t], t))
# sensitivity: drop extreme-gap (possible futures roll) events
rows.append(metrics(res[~res.extreme_gap_in_window], "all_excl_extreme_gap"))
out = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(out.round(4).to_string(index=False))
out.to_csv(f"{BASE}/files/aml-meta-label-rf-v1-results.csv", index=False)

# feature importance on full sample (descriptive only)
m = RandomForestClassifier(n_estimators=500, max_depth=6, min_samples_leaf=50,
                           max_features="sqrt", n_jobs=-1, random_state=42)
m.fit(res[FEATS], res.label)
imp = pd.Series(m.feature_importances_, index=FEATS).sort_values(ascending=False)
print("\nMDI importance (full-sample, descriptive):\n", imp.round(4).to_string())
imp.to_csv(f"{BASE}/files/aml-meta-label-rf-v1-importance.csv")
