# Can a Machine-Learning Filter Improve a Simple Trading Rule?

Advanced Machine Learning project (CentraleSupélec × ESSEC MSc DSBA), December 2026.

This README explains the project in plain terms, without assuming the reader knows
López de Prado's *Advances in Financial Machine Learning* (AFML), the book the
pipeline is based on. A short glossary of the book's terminology is included below.

## The idea in one paragraph

A simple momentum rule says, for each asset, "go long" or "go short". On its own
this rule roughly breaks even, because many of its trades lose money. Instead of
asking machine learning to predict market direction (very hard), we ask it an
easier question: **given that the rule wants to trade, is this particular trade
likely to make money?** A random forest learns to answer that question from past
trades, and we only take the trades it approves. The project tests whether this
filter genuinely improves realised performance, or whether the apparent gain is
an artefact of one lucky train/test split.

## Background concepts (AFML terminology, explained)

- **Event.** Prices are a continuous time series, but trades happen at discrete
  moments. Each time the primary rule signals a trade, that moment is an
  *event*. Here: one event every 5 trading days per asset, after a 252-day
  warm-up, giving roughly 30,000 events across 50 assets.

- **Triple-barrier labelling.** To label a past event, we look at what happened
  after entry and stop at the first of three "barriers": a profit-taking barrier
  (+2σ), a stop-loss barrier (−2σ), or a time barrier (10 trading days).
  σ is a volatility estimate from realised variance. If the profit barrier is hit
  first, the label is 1 ("this trade paid off"); otherwise 0. This labels trades
  by their actual outcome under realistic exit rules, instead of by the sign of
  the return at an arbitrary fixed horizon.

- **Meta-labelling.** The labelling is "meta" because the model does not learn
  "will the price go up?" — it learns "will the primary rule's bet pay off?".
  The work is split in two: the primary rule chooses the *side* (long/short),
  the secondary ML model chooses *whether to trade at all* (and, in general,
  how much). Predicting the success of an existing rule is usually easier than
  predicting the market from scratch, and it lets the ML model focus on
  rejecting bad trades rather than finding good ones.

- **Purged cross-validation.** In finance, labels overlap in time: an event's
  10-day outcome window can overlap the training period of a neighbouring event,
  leaking future information into training and inflating scores. *Purging*
  removes training events whose outcome windows overlap the test set, and an
  *embargo* additionally drops a buffer period after each test block. This
  project uses date-blocked purged CV with a 10-day embargo.

- **Combinatorial purged CV (CPCV).** A single backtest path can be lucky.
  CPCV splits the sample into 6 blocks, tests on every combination of 2 blocks
  (15 splits), and recombines them into 5 complete out-of-sample paths. If the
  result holds on all paths, it is unlikely to be a split artefact.

## Method

- **Primary rule**: 60-day time-series momentum sets the side (long/short).
- **Labels**: triple-barrier as above (±2σ, σ from the 20-day mean of
  sqrt(realised variance), 10-day vertical barrier).
- **Secondary model**: random forest (course Session 7, trees/forests/boosting)
  predicts P(trade pays off); trades are taken only when the probability
  exceeds 0.5. XGBoost is run as a comparison. Features describe the market
  context at entry (volatility, trend strength, recent returns, asset class).
- **Validation**: purged CV with embargo for the main table; CPCV (5 paths)
  as a robustness check; cost and era sensitivity analyses.
- **Data**: VOLARE realised-variance dataset (Cipollini et al. 2026,
  doi:10.48550/arXiv.2602.19732) — 40 stocks (2015–2026), 5 futures and
  5 FX pairs (2009–2026). Stock splits are back-adjusted; futures roll gaps
  are flagged and shown not to drive the results.

## Main results (formal recomputation, random forest depth=4)

- Taking every trade at fixed size: **−0.68 bps per event**.
  Taking only trades the filter approves: **+5.20 bps per event** (gross of costs).
- The gain comes almost entirely from rejecting short trades: the short side
  improves from **−16.96 to −1.29 bps per event** (only 12.3% of shorts pass
  the filter), while filtered longs (+9.63) slightly underperform fixed size
  (+10.42). In this sample — mostly a bull market with survivorship bias in the
  stock universe — momentum shorts systematically lose, and the filter's main
  job is to refuse them.
- CPCV: all **5/5 paths** are filter-positive (mean +4.39 bps/event), so the
  result is not a single-split artefact.
- Honest limits: break-even transaction cost is **8.40 bps per trade**; at
  10 bps round-trip cost the filtered strategy turns negative. Gains are
  concentrated after equities enter the sample in 2015 and have thinned in
  2020–2026.

**Conclusion.** Meta-labelling's value here is not picking better trades but
refusing bad ones — above all the systematically losing short signals. The
secondary model adds value as a risk filter, not as a direction predictor.

## Data availability

The raw VOLARE CSVs (~99 MB in total: stocks ~73 MB, forex ~13 MB, futures
~13 MB) are **not included in this repository** because of their size. They are
stored in the author's Google Drive (`01_研究` folder:
`realized_variance_stocks_20261030.csv` and the forex/futures counterparts).
Download the VOLARE dataset from its source (citation above) and place the
three CSVs alongside the scripts to reproduce. Derived event tables and
out-of-fold predictions (`.csv.gz`) are likewise kept locally.

## Repository structure

- `aml_pipeline_check.py` — data checks, event construction, triple-barrier labelling
- `aml_meta_label_rf_v1.py` — random-forest secondary model (main experiment)
- `aml_meta_label_xgb_v1.py` — XGBoost comparison
- `aml_rf_tuning_calibration.py` — hyperparameter tuning and probability calibration
- `aml_cpcv_rf_2026-12-14.py` — combinatorial purged CV
- `aml_formal_main_table_2026-12-15.py` — formal main-table recomputation
- `results/` — result notes (`.md`) and tables (`.csv`): formal main table,
  CPCV paths, cost/era sensitivity, project design, report skeleton

## References

- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
  (Ch. 3 labelling and meta-labelling; Ch. 7 purged cross-validation;
  Ch. 12 CPCV.)
- Cipollini et al. (2026). VOLARE realised-variance dataset.
  doi:10.48550/arXiv.2602.19732
