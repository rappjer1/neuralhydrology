# Standard ClassicalLSTM Quantile CDF Diagnostic

- run_dir: `experiments\runs\classicallstm_standard_quantile_lastn_seed111_0406_095513`
- checkpoint: `model_epoch003.pt`
- period: `test`
- model: `classicallstm`
- loss: `PinballLoss`
- hidden_size: `128`
- seq_length: `365`
- batch_size: `256`
- epochs: `3`
- static_attributes_count: `26`
- quantiles: `[0.05, 0.1, 0.5, 0.9, 0.95]`
- monotonic_quantiles: `True`

## Per-Basin Summary

- basin_count: 531
- skipped_count: 0
- q50_nse_valid_count: 531
- median_q50_nse: 0.730493
- median_q50_kge: 0.701079
- median_q50_mae: 0.432597
- median_q50_rmse: 1.279560
- median_mean_pinball: 0.112902
- fraction_q50_nse_gt_0: 0.988701
- fraction_q50_nse_gt_0_5: 0.911488
- fraction_q50_nse_gt_0_7: 0.585687

## Overall Physical-Space Summary

- finite_sample_count: 1939212
- mean_pinball: 0.133539
- q50_mae: 0.510897
- q50_rmse: 1.775975
- q50_bias: -0.103395
- q05_q95_coverage: 0.786428
- q10_q90_coverage: 0.722572
- q05_q95_coverage_error: 0.113572
- q10_q90_coverage_error: 0.077428
- q05_q95_width: 1.978350
- q10_q90_width: 1.465814
- crossing_rate: 0.000000
- pinball_q005: 0.054252
- pinball_q010: 0.093041
- pinball_q050: 0.255448
- pinball_q090: 0.158051
- pinball_q095: 0.106901

## Reliability

- q0.05: observed_fraction=0.171321, error=0.121321, pinball=0.054252
- q0.1: observed_fraction=0.196074, error=0.096074, pinball=0.093041
- q0.5: observed_fraction=0.597373, error=0.097373, pinball=0.255448
- q0.9: observed_fraction=0.918646, error=0.018646, pinball=0.158051
- q0.95: observed_fraction=0.957748, error=0.007748, pinball=0.106901

## Generated Files

- `experiments\results\standard_quantile_lastn\test\classicallstm_standard_quantile_lastn_seed111_per_basin_metrics.csv`
- `experiments\results\standard_quantile_lastn\test\classicallstm_standard_quantile_lastn_seed111_summary.csv`
- `experiments\results\standard_quantile_lastn\test\classicallstm_standard_quantile_lastn_seed111_reliability.csv`
- `experiments\figures\standard_quantile_lastn\test\cdf_classicallstm_standard_quantile_lastn_seed111_q50_nse.png`
- `experiments\figures\standard_quantile_lastn\test\cdf_classicallstm_standard_quantile_lastn_seed111_q50_nse.pdf`
- `experiments\figures\standard_quantile_lastn\test\cdf_classicallstm_standard_quantile_lastn_seed111_q50_kge.png`
- `experiments\figures\standard_quantile_lastn\test\cdf_classicallstm_standard_quantile_lastn_seed111_q50_kge.pdf`
- `experiments\figures\standard_quantile_lastn\test\cdf_classicallstm_standard_quantile_lastn_seed111_q50_mae.png`
- `experiments\figures\standard_quantile_lastn\test\cdf_classicallstm_standard_quantile_lastn_seed111_q50_mae.pdf`
- `experiments\figures\standard_quantile_lastn\test\cdf_standard_cudalstm_vs_classicallstm_standard_quantile_lastn_seed111_q50_nse.png`
- `experiments\figures\standard_quantile_lastn\test\cdf_standard_cudalstm_vs_classicallstm_standard_quantile_lastn_seed111_q50_nse.pdf`
- `experiments\figures\standard_quantile_lastn\test\cdf_standard_cudalstm_vs_classicallstm_standard_quantile_lastn_seed111_q50_kge.png`
- `experiments\figures\standard_quantile_lastn\test\cdf_standard_cudalstm_vs_classicallstm_standard_quantile_lastn_seed111_q50_kge.pdf`
- `experiments\figures\standard_quantile_lastn\test\cdf_standard_cudalstm_vs_classicallstm_standard_quantile_lastn_seed111_q50_mae.png`
- `experiments\figures\standard_quantile_lastn\test\cdf_standard_cudalstm_vs_classicallstm_standard_quantile_lastn_seed111_q50_mae.pdf`
