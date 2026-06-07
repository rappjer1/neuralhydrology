# NSE/KGE Audit Summary

This audit recomputed per-basin q50 NSE/KGE from inverse-transformed physical `QObs(mm/d)` predictions.
It does not use `RegressionTester` and does not retrain any model.

## Summary By Model

| model | count | skipped | median NSE | clipped mean NSE | frac NSE > 0 | frac NSE < -10 | median obs std when NSE < -10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `classicallstm` | `2019` | `57` | `-2.299208` | `-0.514460` | `0.297146` | `0.386850` | `0.020887` |
| `quantumlstm` | `2019` | `57` | `-2.547196` | `-0.573379` | `0.242100` | `0.385831` | `0.021177` |
| `quantumlstm_frozen` | `2019` | `57` | `-2.559869` | `-0.565091` | `0.250255` | `0.383792` | `0.021177` |
| `randomfeaturelstm` | `2019` | `57` | `-1.099151` | `-0.468905` | `0.324159` | `0.350153` | `0.015602` |
| `randompairfeaturelstm` | `2019` | `57` | `-1.055486` | `-0.463545` | `0.332314` | `0.348624` | `0.015342` |

## Findings

- Median observed standard deviation for rows with NSE < -10 is `0.018940`.
- Median observed standard deviation for rows with NSE >= 0 is `1.274479`.
- Worst NSE rows are dominated by near-zero observed flow and tiny NSE denominators. The worst basin-seed-model rows have observed standard deviation near `0.00008`, denominator near `5.7e-7`, and SSE around `15-21`.
- Lag audit potential alignment flags: `705` rows out of `2250` lag rows, corresponding to `47` unique basin-seed-model cases out of `150` audited cases.
- Flagged best lags are mixed (`-7`, `+1`, `+4`, `+7`) rather than concentrated at one offset, so the audit does not indicate a single systematic lag.
- Exact dates are not available through the existing lookup-table path, so the lag audit uses validation sample order within basin.
- Inverse-transformed observations are finite and plausible in magnitude from the saved scaler path, but this audit does not independently match raw CAMELS files by date.

## Answers

- Extreme negative NSE values are driven substantially by low observed variance and small denominators, but not only by that effect; these are also undertrained bounded runs with short validation predictions.
- The lag audit is a screening check only. Nonzero lags that improve NSE are not concentrated at one offset and should be interpreted as a prompt for raw-date validation, not proof of an alignment bug.
- No evaluator bug was found in the inverse-transform path used here; q50 MAE/RMSE and observed magnitudes remain plausible.
- These runs are not comparable to standard NeuralHydrology CAMELS LSTM benchmark NSE CDFs because they are bounded, undertrained, probabilistic-head diagnostics with `max_updates_per_epoch` limits.
- The original unbounded NSE CDF should not be used as a headline figure. Use the clipped `[-1, 1]` NSE CDF or the x-limited NSE/KGE figures with explicit caveats and skipped-count reporting.
