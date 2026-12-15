"""XGBoost counterpart to aml_meta_label_rf_v1.py: identical events, features,
date-block purged CV (embargo 10d) and metrics, so RF vs XGBoost is an
apples-to-apples Session-7 comparison. No transaction costs in this table;
cost/era sensitivity is applied to OOF predictions afterwards."""
import numpy as np, pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss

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

def make_model():
    return XGBClassifier(n_estimators=400, max_depth=3, learning_rate=0.03,
                         subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
                         reg_lambda=1.0, eval_metric="logloss",
                         n_jobs=-1, random_state=42)

def purged_oof(d, n_splits=5, embargo_days=10):
    d = d.sort_values("date").reset_index(drop=True)
    bounds = pd.qcut(d.date.rank(method="first"), n_splits, labels=False)
    p = np.full(len(d), np.nan)
    for k in range(n_splits):
        test = bounds == k
        t0, t1 = d.loc[test, "date"].min(), d.loc[test, "exit_date"].max()
        train = (~test) & ~((d.date <= t1) & (d.exit_date >= t0)) \
                & ~((d.date > t1) & (d.date <= t1 + pd.Timedelta(days=embargo_days)))
        m = make_model()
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
res.to_csv(f"{BASE}/hidden_files/aml-data/aml_oof_xgb_v1.csv.gz", index=False)
rows = [metrics(res, "all_symmetric"),
        metrics(res[res.side > 0], "long_only"),
        metrics(res[res.side < 0], "short_only")]
for t in ["stocks", "futures", "forex"]:
    rows.append(metrics(res[res.asset_type == t], t))
rows.append(metrics(res[~res.extreme_gap_in_window], "all_excl_extreme_gap"))
out = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(out.round(4).to_string(index=False))
out.to_csv(f"{BASE}/files/aml-meta-label-xgb-v1-results.csv", index=False)

m = make_model(); m.fit(res[FEATS], res.label)
imp = pd.Series(m.feature_importances_, index=FEATS).sort_values(ascending=False)
print("\nXGB importance (full-sample, descriptive):\n", imp.round(4).to_string())
imp.to_csv(f"{BASE}/files/aml-meta-label-xgb-v1-importance.csv")
