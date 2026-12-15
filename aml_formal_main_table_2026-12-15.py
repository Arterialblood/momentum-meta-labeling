"""Formal main-table recomputation for AML report (2026-12-15).

Primary model: RF depth=4, leaf=50, 300 trees (selected 2026-12-13 by
AUC/log-loss in tuning grid; same config as CPCV main configuration).
Comparison: XGBoost v1 params. Same protocol as v1: 29,917 events,
12 features, date-blocked 5-fold purged CV + 10d embargo, event-equal,
gross of costs unless stated. Filter rule p>0.5.
"""
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
from xgboost import XGBClassifier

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
df = df.sort_values("date").reset_index(drop=True)
bounds = pd.qcut(df.date.rank(method="first"), 5, labels=False)

def oof(make):
    p = np.full(len(df), np.nan)
    for k in range(5):
        test = bounds == k
        t0, t1 = df.loc[test, "date"].min(), df.loc[test, "exit_date"].max()
        train = (~test) & ~((df.date <= t1) & (df.exit_date >= t0)) \
                & ~((df.date > t1) & (df.date <= t1 + pd.Timedelta(days=10)))
        m = make(); m.fit(df.loc[train, FEATS], df.loc[train, "label"])
        p[test] = m.predict_proba(df.loc[test, FEATS])[:, 1]
        print(f"fold {k}: n_test={test.sum()} n_train={train.sum()}")
    return p

df["p_rf"] = oof(lambda: RandomForestClassifier(
    n_estimators=300, max_depth=4, min_samples_leaf=50,
    max_features="sqrt", n_jobs=-1, random_state=42))
df["p_xgb"] = oof(lambda: XGBClassifier(
    n_estimators=400, max_depth=3, learning_rate=0.03, subsample=0.8,
    colsample_bytree=0.8, min_child_weight=20, reg_lambda=1.0,
    eval_metric="logloss", n_jobs=-1, random_state=42))
df.to_csv(f"{BASE}/hidden_files/aml-data/aml_oof_formal_2026-12-15.csv.gz", index=False)

def row(d, label):
    out = {"subset": label, "n": len(d),
           "fixed_bps": d.exit_ret.mean() * 1e4}
    for tag, col in [("rf", "p_rf"), ("xgb", "p_xgb")]:
        p = d[col].values; taken = p > 0.5
        out[f"{tag}_auc"] = roc_auc_score(d.label, p)
        out[f"{tag}_filter_bps"] = (taken * d.exit_ret.values).mean() * 1e4
        out[f"{tag}_exposure"] = taken.mean()
    out["rf_logloss"] = log_loss(d.label, d.p_rf)
    out["rf_brier"] = brier_score_loss(d.label, d.p_rf)
    return out

rows = [row(df, "all_symmetric"), row(df[df.side > 0], "long_only"),
        row(df[df.side < 0], "short_only")]
for t in ["stocks", "futures", "forex"]:
    rows.append(row(df[df.asset_type == t], t))
rows.append(row(df[~df.extreme_gap_in_window], "all_excl_extreme_gap"))
main = pd.DataFrame(rows)
main.to_csv(f"{BASE}/files/aml-formal-main-table-2026-12-15.csv", index=False)
print(main.round(4).to_string(index=False))

# cost sensitivity (RF formal): round-trip cost charged per trade taken
r = df.exit_ret.values; taken = (df.p_rf.values > 0.5).astype(float)
cost_rows = []
for c in [0, 5, 10]:
    cost_rows.append({"cost_bps": c,
                      "fixed_net_bps": r.mean() * 1e4 - c,
                      "filter_net_bps": (taken * r).mean() * 1e4 - c * taken.mean()})
cost = pd.DataFrame(cost_rows)
breakeven = (taken * r).mean() * 1e4 / taken.mean()
eq = df[df.asset_type == "stocks"]
eq_taken = (eq.p_rf.values > 0.5).astype(float)
breakeven_eq = (eq_taken * eq.exit_ret.values).mean() * 1e4 / eq_taken.mean()
print(cost.round(3).to_string(index=False))
print(f"breakeven all={breakeven:.2f} bps/trade, equities={breakeven_eq:.2f}")

# era split (RF formal)
era_rows = []
for label, lo, hi in [("2010-2014", "2010", "2014"), ("2015-2019", "2015", "2019"),
                      ("2020-2026", "2020", "2026")]:
    d = df[(df.date.dt.year >= int(lo)) & (df.date.dt.year <= int(hi))]
    era_rows.append(row(d, label))
era = pd.DataFrame(era_rows)
print(era.round(4).to_string(index=False))

# cohort-equal (entry-date) appendix check, RF formal
g = df.assign(filt=(df.p_rf > 0.5) * df.exit_ret).groupby("date").agg(
    fixed=("exit_ret", "mean"), filt=("filt", "mean"))
print(f"cohort-equal fixed={g.fixed.mean()*1e4:.2f} filter={g.filt.mean()*1e4:.2f} bps/cohort, n_cohorts={len(g)}")

def fmt(d):
    return (f"| {d.subset} | {d.n:,} | {d.fixed_bps:+.2f} | {d.rf_filter_bps:+.2f} "
            f"| {d.rf_exposure:.1%} | {d.rf_auc:.3f} | {d.xgb_filter_bps:+.2f} "
            f"| {d.xgb_exposure:.1%} | {d.xgb_auc:.3f} |")

md = f"""# AML 正式版主表复算（2026-12-15）

脚本 `aml_formal_main_table_2026-12-15.py`；结果
`aml-formal-main-table-2026-12-15.csv`，OOF 预测存
`hidden_files/aml-data/aml_oof_formal_2026-12-15.csv.gz`。
口径：29,917 事件、12 特征、按日期 5 块 purged CV + 10 天 embargo、
事件等权、毛收益未扣成本（成本敏感性单列）、filter 为 p>0.5。
主模型 RF depth=4、leaf=50、300 棵（2026-12-13 调参网格按
AUC/log-loss 选定，与 CPCV 主配置一致）；XGBoost 沿用 v1 参数作对照。
本表替换骨架与 v1 文件中的预跑数字（v1 RF 为 depth=6）。

## 主表（每事件 bps，未扣成本）

| 子集 | n | 固定仓位 | RF filter | RF 放行率 | RF AUC | XGB filter | XGB 放行率 | XGB AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
""" + "\n".join(fmt(d) for d in main.itertuples()) + f"""

- RF 全样本 log-loss {main.iloc[0].rf_logloss:.4f}、Brier {main.iloc[0].rf_brier:.4f}。
- 机制不变：增益来自拒绝大多数空头；做多 filter 仍低于做多固定仓位。

## 成本敏感性（RF 主模型，往返成本/笔）

| 成本 | 固定仓位净 bps/事件 | filter 净 bps/事件 |
|---:|---:|---:|
""" + "\n".join(f"| {d.cost_bps:.0f} bps | {d.fixed_net_bps:+.2f} | {d.filter_net_bps:+.2f} |"
                for d in cost.itertuples()) + f"""

- filter 盈亏平衡成本 {breakeven:.2f} bps/笔（全部）、{breakeven_eq:.2f} bps/笔（股票）。

## 时代拆分（RF 主模型，每事件 bps）

| 时代 | n | 固定仓位 | RF filter | 放行率 | AUC |
|---|---:|---:|---:|---:|---:|
""" + "\n".join(f"| {d.subset} | {d.n:,} | {d.fixed_bps:+.2f} | {d.rf_filter_bps:+.2f} | {d.rf_exposure:.1%} | {d.rf_auc:.3f} |"
                for d in era.itertuples()) + f"""

## 附录口径

- 入场日 cohort 等权（{len(g):,} 个 cohort）：固定仓位 {g.fixed.mean()*1e4:+.2f} bps/cohort，
  RF filter {g.filt.mean()*1e4:+.2f} bps/cohort。主口径仍为事件等权，
  两者差异来自事件密度随时间变化（2015 年股票入样后事件数大增）。

## 剩余

- 只剩写 5 页报告并在 2026-12-17 23:00 前提交；Deflated Sharpe
  不做则在报告中声明（事件重叠、每事件收益不可直接年化）。
"""
with open(f"{BASE}/files/aml-formal-main-table-2026-12-15.md", "w") as f:
    f.write(md)
print("written md")
