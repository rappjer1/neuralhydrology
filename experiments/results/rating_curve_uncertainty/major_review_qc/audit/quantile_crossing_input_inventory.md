# Quantile Crossing Input Inventory

This inventory checks whether inputs exist for a later crossing audit; it does not run the crossing analysis.

| period | model | seed | cache file | q005/q010/q050/q090/q095 arrays | sample count | metadata file |
|---|---|---|---|---|---:|---|
| test | classicallstm | 111 | `experiments/results/rating_curve_uncertainty/prediction_cache/test__classicallstm__seed111.npz` | yes | 1939212 | `experiments/results/rating_curve_uncertainty/prediction_cache/test__classicallstm__seed111.json` |
| test | classicallstm | 222 | `experiments/results/rating_curve_uncertainty/prediction_cache/test__classicallstm__seed222.npz` | yes | 1939212 | `experiments/results/rating_curve_uncertainty/prediction_cache/test__classicallstm__seed222.json` |
| test | classicallstm | 333 | `experiments/results/rating_curve_uncertainty/prediction_cache/test__classicallstm__seed333.npz` | yes | 1939212 | `experiments/results/rating_curve_uncertainty/prediction_cache/test__classicallstm__seed333.json` |
| test | classicallstm_ensemble | ensemble | `experiments/results/rating_curve_uncertainty/prediction_cache/test__classicallstm_ensemble__seedensemble.npz` | yes | 1939212 | `experiments/results/rating_curve_uncertainty/prediction_cache/test__classicallstm_ensemble__seedensemble.json` |
| validation | classicallstm | 111 | `experiments/results/rating_curve_uncertainty/prediction_cache/validation__classicallstm__seed111.npz` | yes | 1745397 | `experiments/results/rating_curve_uncertainty/prediction_cache/validation__classicallstm__seed111.json` |
| validation | classicallstm | 222 | `experiments/results/rating_curve_uncertainty/prediction_cache/validation__classicallstm__seed222.npz` | yes | 1745397 | `experiments/results/rating_curve_uncertainty/prediction_cache/validation__classicallstm__seed222.json` |
| validation | classicallstm | 333 | `experiments/results/rating_curve_uncertainty/prediction_cache/validation__classicallstm__seed333.npz` | yes | 1745397 | `experiments/results/rating_curve_uncertainty/prediction_cache/validation__classicallstm__seed333.json` |
| validation | classicallstm_ensemble | ensemble | `experiments/results/rating_curve_uncertainty/prediction_cache/validation__classicallstm_ensemble__seedensemble.npz` | yes | 1745397 | `experiments/results/rating_curve_uncertainty/prediction_cache/validation__classicallstm_ensemble__seedensemble.json` |

## Finding

- Seed-level quantile predictions are available: True.
- Ensemble-level quantile predictions are available: True.
- The deterministic ensemble cache has `qsim_mm_d` and `q050`, not the five quantile arrays, so it is not an input for q05 <= q10 <= q50 <= q90 <= q95 crossing checks.
- The ensemble builder checks monotonicity after averaging quantile seeds in `experiments/rating_curve_uncertainty/build_ensemble_prediction_cache.py:203-222`, but the requested crossing analysis has not been run here.
