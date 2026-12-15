"""AML project pipeline check (2026-12-13).

Validates the VOLARE 50-asset panel, checks futures overnight gaps
(roll-jump proxy) and stock split-like jumps, then builds weekly
time-series-momentum events with triple-barrier meta-labels.
No ML model is trained here: scikit-learn/XGBoost are not installed
in this environment (checked 2026-12-13).
"""
import glob
import numpy as np
import pandas as pd

DATA = "workspace/goals/course-projects-and-assignments/hidden_files/aml-data"
OUT_EVENTS = f"{DATA}/aml_events_v1.csv.gz"

frames = []
for f in sorted(glob.glob(f"{DATA}/realized_variance_*.csv")):
    frames.append(pd.read_csv(f, parse_dates=["date"]))
df = pd.concat(frames, ignore_index=True).sort_values(["symbol", "date"])
print(f"rows={len(df)} assets={df.symbol.nunique()} "
      f"range={df.date.min().date()}..{df.date.max().date()}")
print(df.groupby("asset_type").agg(rows=("symbol", "size"),
      assets=("symbol", "nunique"), start=("date", "min"), end=("date", "max")))
print("dup symbol-date:", df.duplicated(["symbol", "date"]).sum(),
      "| missing OHLC:", df[["open_price", "close_price", "high_price", "low_price"]].isna().sum().sum(),
      "| nonpositive close:", (df.close_price <= 0).sum(),
      "| high<low:", (df.high_price < df.low_price).sum())

# --- Split adjustment (stocks): prices are NOT split-adjusted.
# 14 overnight gaps match integer split ratios (e.g. GOOGL 20:1 on
# 2022-07-18, GE 1:8 reverse on 2021-08-02). Back-adjust OHLC before
# each split by the inferred integer ratio.
df["split_ratio"] = np.nan
for sym, sub in df[df.asset_type == "stocks"].groupby("symbol"):
    idx = sub.index.to_numpy()
    prev_close = sub.close_price.shift(1)
    gap = np.log(sub.open_price / prev_close)
    for pos in np.where(gap.abs() > 0.35)[0]:
        ratio = np.exp(-gap.iloc[pos]) if gap.iloc[pos] < 0 else 1 / np.exp(gap.iloc[pos])
        ratio = round(ratio)  # shares after / before, e.g. 20 or 0.125 via reverse below
        factor = 1 / ratio if gap.iloc[pos] < 0 else round(np.exp(gap.iloc[pos]))
        cols = ["open_price", "close_price", "high_price", "low_price"]
        df.loc[idx[:pos], cols] = df.loc[idx[:pos], cols] * factor
        df.loc[idx[pos], "split_ratio"] = 1 / factor
        print(f"split-adjust {sym} {sub.date.iloc[pos].date()} factor={factor:.4f}")
print("splits adjusted:", df.split_ratio.notna().sum())

g = df.groupby("symbol", group_keys=False)
df["ret"] = g.close_price.apply(lambda s: np.log(s / s.shift(1)))
df["gap"] = np.log(df.open_price / g.close_price.shift(1))
df["sigma"] = np.sqrt(df.rv5.clip(lower=0))
df["sigma20"] = g.sigma.apply(lambda s: s.rolling(20).mean())

print("\nLargest |daily log returns| per asset type (split/roll check):")
for t, sub in df.groupby("asset_type"):
    top = sub.reindex(sub.ret.abs().sort_values(ascending=False).index).head(5)
    print(t)
    print(top[["date", "symbol", "ret", "gap", "sigma"]].to_string(index=False))

print("\nOvernight gaps > 5x prior-day sigma, by type:")
df["gap_z"] = df.gap / g.sigma.shift(1)
print(df.assign(big=df.gap_z.abs() > 5).groupby("asset_type").big.agg(["sum", "mean"]))

# --- Events: every 5 trading days per asset, 60d momentum side ---
MOM, HORIZON, STEP, K = 60, 10, 5, 2.0
events = []
for sym, sub in df.groupby("symbol"):
    sub = sub.reset_index(drop=True)
    mom = np.log(sub.close_price / sub.close_price.shift(MOM))
    for t in range(252, len(sub) - HORIZON, STEP):
        if not np.isfinite(mom[t]) or mom[t] == 0 or not np.isfinite(sub.sigma20[t]):
            continue
        side = 1 if mom[t] > 0 else -1
        entry = sub.close_price[t]
        barrier = K * sub.sigma20[t]  # log-return barrier
        label, exit_ret, t_exit, ambiguous = 0, None, t + HORIZON, False
        for j in range(t + 1, t + HORIZON + 1):
            up = side * np.log(sub.high_price[j] / entry) if side > 0 \
                else side * np.log(sub.low_price[j] / entry)
            dn = side * np.log(sub.low_price[j] / entry) if side > 0 \
                else side * np.log(sub.high_price[j] / entry)
            if up >= barrier and dn <= -barrier:
                ambiguous, t_exit = True, j
                exit_ret = side * np.log(sub.close_price[j] / entry)
                break
            if up >= barrier:
                label, exit_ret, t_exit = 1, barrier, j
                break
            if dn <= -barrier:
                label, exit_ret, t_exit = 0, -barrier, j
                break
        if exit_ret is None:
            exit_ret = side * np.log(sub.close_price[t + HORIZON] / entry)
            label = int(exit_ret > 0)
        events.append(dict(
            date=sub.date[t], symbol=sym, asset_type=sub.asset_type[t],
            side=side, mom60=mom[t], sigma20=sub.sigma20[t],
            rv5=sub.rv5[t], jump=sub.rv5[t] - sub.bv5[t],
            semivar_asym=(sub.rsp5[t] - sub.rsn5[t]) / max(sub.rsp5[t] + sub.rsn5[t], 1e-12),
            rq5=sub.rq5[t], label=label, exit_ret=exit_ret,
            days_held=t_exit - t, ambiguous=ambiguous,
            exit_date=sub.date[t_exit],
            # futures roll-jump sensitivity flag: extreme overnight gap
            # inside the holding window (unadjusted continuous contract)
            extreme_gap_in_window=bool(
                (sub.gap.iloc[t + 1:t + HORIZON + 1].abs() > 0.10).any())))
ev = pd.DataFrame(events)
ev.to_csv(OUT_EVENTS, index=False)
print(f"\nevents={len(ev)} ambiguous both-barrier same day={ev.ambiguous.sum()} "
      f"({ev.ambiguous.mean():.2%}) -> {OUT_EVENTS}")
print(ev.groupby("asset_type").agg(
    events=("label", "size"), assets=("symbol", "nunique"),
    meta_label_1_rate=("label", "mean"), mean_exit_ret=("exit_ret", "mean"),
    median_days_held=("days_held", "median")))
print("\nBaseline (fixed size, no meta-labeling, gross of costs):")
print(f"  mean event return={ev.exit_ret.mean():.4%}  hit rate={(ev.exit_ret>0).mean():.2%}  "
      f"per-event Sharpe={ev.exit_ret.mean()/ev.exit_ret.std():.3f}")
print("  by side:\n", ev.groupby("side").exit_ret.agg(["count", "mean"]))
print("  by decade-ish period:\n",
      ev.groupby(ev.date.dt.year // 5 * 5).exit_ret.agg(["count", "mean"]))

print("\nAfter split adjustment, largest |stock daily log return|:",
      df[df.asset_type == "stocks"].ret.abs().max().round(4))
print("events with extreme (>10% log) overnight gap in window:",
      int(ev.extreme_gap_in_window.sum()), "of", len(ev))
clean = ev[~ev.extreme_gap_in_window]
print(f"baseline excl. flagged: mean={clean.exit_ret.mean():.4%} "
      f"hit={(clean.exit_ret>0).mean():.2%}")
print("\nmean exit return by asset_type x side:")
print(ev.pivot_table(index="asset_type", columns="side",
                     values="exit_ret", aggfunc=["count", "mean"]))
