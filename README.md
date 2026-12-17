# Can meta-labeling improve time-series momentum?

A 60-day momentum rule chooses the direction of each trade. A random forest decides whether to take it. Across 29,917 signals, the filter raised the mean gross return from −0.68 to +5.20 basis points per signal. Most of the gain came from skipping shorts.

## Performance over time

![Cumulative event returns for filtered and unfiltered 60-day momentum](figures/cumulative.png)

Each signal has equal weight. Skipped signals contribute zero. Holding periods overlap, so the curve sums gross event returns and cannot be interpreted as portfolio wealth or annualized.

## Which trades did the filter skip?

![Long and short returns before and after filtering](figures/long-short.png)

| Signals | Count | Unfiltered (bps) | Filtered (bps) | Accepted |
| --- | ---: | ---: | ---: | ---: |
| All | 29,917 | −0.68 | +5.20 | 62.0% |
| Long | 17,796 | +10.42 | +9.63 | 95.8% |
| Short | 12,121 | −16.96 | −1.29 | 12.3% |

The filter reduced short-side losses. Shorts still lost money on average, and long-side performance fell slightly. The equity sample has survivorship bias and covers a largely rising market. The results may reflect a preference for long exposure in this sample.

## Method and validation

- **Universe.** 40 equities from 2015 and five futures and five FX pairs from 2009, through 2026. Stock splits are back-adjusted and large futures roll gaps are flagged.
- **Signals.** Sample every five trading days per asset after a 252-day warm-up. The sign of trailing 60-day momentum determines the side.
- **Triple barriers.** Label a signal positive if it reaches the profit target before the stop or the 10-day time limit. The price barriers are ±2σ, using the 20-day mean of the square root of realized variance for σ.
- **Filter.** Use volatility, trend, recent returns and asset class at entry. The main random forest has 300 trees, maximum depth 4 and minimum leaf size 50. Take trades when the estimated probability exceeds 0.5. XGBoost gives +3.42 bps per signal in the same comparison.
- **Validation.** Use five date blocks, purge overlapping training events and apply a 10-day embargo. For combinatorial purged cross-validation (CPCV), hold out two of six blocks at a time and recombine 15 splits into five paths.

![Gross returns across five CPCV paths](figures/cpcv.png)

Mean gross return was +4.39 bps per signal across the five paths. They share observations and cannot be treated as independent trials.

## Transaction costs

![Net return versus round-trip cost per executed trade](figures/costs.png)

Costs apply only to executed trades. At 5 bps per round trip the filter earned +2.10 bps per signal. At 10 bps it lost 0.99 bps. The estimated break-even cost was 8.40 bps per trade.

## Data and reproduction

Use the [VOLARE realized-variance dataset](https://doi.org/10.48550/arXiv.2602.19732). Place the three `realized_variance_*.csv` files for stocks, futures and FX in `hidden_files/aml-data/` under the repository root. Raw data and derived event-level files are excluded.

Run from the repository root. The scripts write intermediate data under `hidden_files/aml-data/` and summary tables under `results/`. Running them can overwrite existing results.

```bash
python aml_pipeline_check.py
python aml_meta_label_rf_v1.py
python aml_meta_label_xgb_v1.py
python aml_rf_tuning_calibration.py
python aml_formal_main_table_2026-12-15.py
python aml_cpcv_rf_2026-12-14.py
```

See the [main results](results/aml-formal-main-table-2026-12-15.md), [model comparison](results/aml-formal-main-table-2026-12-15.csv) and [CPCV paths](results/aml-cpcv-paths-depth4-2026-12-14.csv). Earlier v1 experiments use different model settings. The figures here use the final depth-4 model.
