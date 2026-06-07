# Standard ClassicalLSTM Quantile CDF Diagnostic

- run_dir: `experiments\runs\classicallstm_standard_quantile_seed111_0206_212710`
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
- median_q50_nse: 0.718276
- median_q50_kge: 0.662958
- median_q50_mae: 0.434316
- median_q50_rmse: 1.308042
- median_mean_pinball: 0.113391
- fraction_q50_nse_gt_0: 0.994350
- fraction_q50_nse_gt_0_5: 0.888889
- fraction_q50_nse_gt_0_7: 0.555556

## Overall Physical-Space Summary

- finite_sample_count: 1939212
- mean_pinball: 0.135459
- q50_mae: 0.516218
- q50_rmse: 1.813377
- q50_bias: -0.157136
- q05_q95_coverage: 0.832379
- q10_q90_coverage: 0.756310
- q05_q95_coverage_error: 0.067621
- q10_q90_coverage_error: 0.043690
- q05_q95_width: 1.899843
- q10_q90_width: 1.392833
- crossing_rate: 0.000000
- pinball_q005: 0.053592
- pinball_q010: 0.093132
- pinball_q050: 0.258109
- pinball_q090: 0.162148
- pinball_q095: 0.110314

## Reliability

- q0.05: observed_fraction=0.110803, error=0.060803, pinball=0.053592
- q0.1: observed_fraction=0.137173, error=0.037173, pinball=0.093132
- q0.5: observed_fraction=0.545257, error=0.045257, pinball=0.258109
- q0.9: observed_fraction=0.893481, error=0.006519, pinball=0.162148
- q0.95: observed_fraction=0.943180, error=0.006820, pinball=0.110314

## Generated Files

- `experiments\results\standard_quantile\test\classicallstm_standard_quantile_seed111_per_basin_metrics.csv`
- `experiments\results\standard_quantile\test\classicallstm_standard_quantile_seed111_summary.csv`
- `experiments\results\standard_quantile\test\classicallstm_standard_quantile_seed111_reliability.csv`
- `experiments\figures\standard_quantile\test\cdf_classicallstm_standard_quantile_q50_nse.png`
- `experiments\figures\standard_quantile\test\cdf_classicallstm_standard_quantile_q50_nse.pdf`
- `experiments\figures\standard_quantile\test\cdf_classicallstm_standard_quantile_q50_kge.png`
- `experiments\figures\standard_quantile\test\cdf_classicallstm_standard_quantile_q50_kge.pdf`
- `experiments\figures\standard_quantile\test\cdf_classicallstm_standard_quantile_q50_mae.png`
- `experiments\figures\standard_quantile\test\cdf_classicallstm_standard_quantile_q50_mae.pdf`
- `experiments\figures\standard_quantile\test\cdf_standard_cudalstm_vs_classical_quantile_q50_nse.png`
- `experiments\figures\standard_quantile\test\cdf_standard_cudalstm_vs_classical_quantile_q50_nse.pdf`
- `experiments\figures\standard_quantile\test\cdf_standard_cudalstm_vs_classical_quantile_q50_kge.png`
- `experiments\figures\standard_quantile\test\cdf_standard_cudalstm_vs_classical_quantile_q50_kge.pdf`
- `experiments\figures\standard_quantile\test\cdf_standard_cudalstm_vs_classical_quantile_q50_mae.png`
- `experiments\figures\standard_quantile\test\cdf_standard_cudalstm_vs_classical_quantile_q50_mae.pdf`
