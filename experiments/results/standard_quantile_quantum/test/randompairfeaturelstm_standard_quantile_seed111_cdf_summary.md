# Standard ClassicalLSTM Quantile CDF Diagnostic

- run_dir: `experiments\runs\randompairfeaturelstm_standard_quantile_seed111_0306_103829`
- checkpoint: `model_epoch003.pt`
- period: `test`
- model: `randompairfeaturelstm`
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
- median_q50_nse: 0.695901
- median_q50_kge: 0.600617
- median_q50_mae: 0.469402
- median_q50_rmse: 1.342643
- median_mean_pinball: 0.124132
- fraction_q50_nse_gt_0: 0.988701
- fraction_q50_nse_gt_0_5: 0.836158
- fraction_q50_nse_gt_0_7: 0.487759

## Overall Physical-Space Summary

- finite_sample_count: 1939212
- mean_pinball: 0.141692
- q50_mae: 0.539792
- q50_rmse: 1.821815
- q50_bias: -0.270637
- q05_q95_coverage: 0.872070
- q10_q90_coverage: 0.765351
- q05_q95_coverage_error: 0.027930
- q10_q90_coverage_error: 0.034649
- q05_q95_width: 1.849338
- q10_q90_width: 1.327612
- crossing_rate: 0.000000
- pinball_q005: 0.052698
- pinball_q010: 0.094169
- pinball_q050: 0.269896
- pinball_q090: 0.173919
- pinball_q095: 0.117778

## Reliability

- q0.05: observed_fraction=0.026793, error=0.023207, pinball=0.052698
- q0.1: observed_fraction=0.045676, error=0.054324, pinball=0.094169
- q0.5: observed_fraction=0.323426, error=0.176574, pinball=0.269896
- q0.9: observed_fraction=0.811026, error=0.088974, pinball=0.173919
- q0.95: observed_fraction=0.898863, error=0.051137, pinball=0.117778

## Generated Files

- `experiments\results\standard_quantile_quantum\test\randompairfeaturelstm_standard_quantile_seed111_per_basin_metrics.csv`
- `experiments\results\standard_quantile_quantum\test\randompairfeaturelstm_standard_quantile_seed111_summary.csv`
- `experiments\results\standard_quantile_quantum\test\randompairfeaturelstm_standard_quantile_seed111_reliability.csv`
- `experiments\figures\standard_quantile_quantum\test\cdf_randompairfeaturelstm_standard_quantile_seed111_q50_nse.png`
- `experiments\figures\standard_quantile_quantum\test\cdf_randompairfeaturelstm_standard_quantile_seed111_q50_nse.pdf`
- `experiments\figures\standard_quantile_quantum\test\cdf_randompairfeaturelstm_standard_quantile_seed111_q50_kge.png`
- `experiments\figures\standard_quantile_quantum\test\cdf_randompairfeaturelstm_standard_quantile_seed111_q50_kge.pdf`
- `experiments\figures\standard_quantile_quantum\test\cdf_randompairfeaturelstm_standard_quantile_seed111_q50_mae.png`
- `experiments\figures\standard_quantile_quantum\test\cdf_randompairfeaturelstm_standard_quantile_seed111_q50_mae.pdf`
- `experiments\figures\standard_quantile_quantum\test\cdf_standard_cudalstm_vs_randompairfeaturelstm_standard_quantile_seed111_q50_nse.png`
- `experiments\figures\standard_quantile_quantum\test\cdf_standard_cudalstm_vs_randompairfeaturelstm_standard_quantile_seed111_q50_nse.pdf`
- `experiments\figures\standard_quantile_quantum\test\cdf_standard_cudalstm_vs_randompairfeaturelstm_standard_quantile_seed111_q50_kge.png`
- `experiments\figures\standard_quantile_quantum\test\cdf_standard_cudalstm_vs_randompairfeaturelstm_standard_quantile_seed111_q50_kge.pdf`
- `experiments\figures\standard_quantile_quantum\test\cdf_standard_cudalstm_vs_randompairfeaturelstm_standard_quantile_seed111_q50_mae.png`
- `experiments\figures\standard_quantile_quantum\test\cdf_standard_cudalstm_vs_randompairfeaturelstm_standard_quantile_seed111_q50_mae.pdf`
