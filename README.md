# AML Meta-Labeling Project

Advanced Machine Learning project (CentraleSupélec × ESSEC MSc DSBA), December 2026.

## Research question

Can meta-labeling genuinely improve the realised performance of a simple trading rule — not which model predicts direction best, but whether a secondary filter adds actual trading value?

## Method

Following the pipeline of López de Prado, *Advances in Financial Machine Learning*:

- **Primary rule**: 60-day time-series momentum sets the side (long/short); one event every 5 trading days after a 252-day warmup.
- **Labels**: triple-barrier (profit-taking / stop-loss at ±2σ, σ from 20-day mean of sqrt(rv5), plus a 10-day vertical barrier).
- **Secondary model**: random forest (course Session 7) learns whether the primary bet will pay off; trades are taken only when predicted probability > 0.5. XGBoost run as comparison.
- **Validation**: purged cross-validation with 10-day embargo, plus combinatorial purged CV (CPCV, N=6, k=2, 5 paths) to rule out a lucky split.
- **Data**: VOLARE realised-variance dataset (Cipollini et al. 2026, doi:10.48550/arXiv.2602.19732) — 40 stocks (2015–2026), 5 futures and 5 FX pairs (2009–2026), ~30k events. Stock splits back-adjusted; futures roll gaps flagged.

## Main results (formal recomputation, RF depth=4)

- Fixed size: **−0.68 bps/event** → meta-label filter: **+5.20 bps/event** (gross).
- The gain comes almost entirely from rejecting shorts: short side improves from **−16.96 to −1.29 bps/event** (only 12.3% of shorts pass the filter), while filtered longs (+9.63) slightly underperform fixed size (+10.42).
- CPCV: 5/5 paths filter-positive (mean +4.39 bps/event), so the result is not a single-split artefact.
- Break-even transaction cost **8.40 bps/trade**; at 10 bps round-trip cost the filtered strategy turns negative. Gains are concentrated after equities enter the sample in 2015 and have thinned in 2020–2026.

Conclusion: meta-labeling's value here is not picking better trades but refusing bad ones — above all the systematically losing short signals in this sample.

## Data availability

The raw VOLARE CSVs (~99 MB in total: stocks ~73 MB, forex ~13 MB, futures ~13 MB) are **not included in this repository** because of their size. They are stored in the author's Google Drive (`01_研究` folder: `realized_variance_stocks_20261030.csv`, forex and futures counterparts) and locally under `hidden_files/aml-data/`. Download the VOLARE dataset from its source (see citation above) and place the three CSVs alongside the scripts to reproduce. Derived event tables and out-of-fold predictions (`.csv.gz`) are likewise kept locally.

## Repository structure

- `aml_pipeline_check.py` — data checks, event construction, triple-barrier labelling
- `aml_meta_label_rf_v1.py` — random-forest secondary model (main experiment)
- `aml_meta_label_xgb_v1.py` — XGBoost comparison
- `aml_rf_tuning_calibration.py` — hyperparameter tuning and probability calibration
- `aml_cpcv_rf_2026-12-14.py` — combinatorial purged CV
- `aml_formal_main_table_2026-12-15.py` — formal main-table recomputation
- `results/` — result notes (`.md`) and tables (`.csv`): formal main table, CPCV paths, cost/era sensitivity, project design, report skeleton
