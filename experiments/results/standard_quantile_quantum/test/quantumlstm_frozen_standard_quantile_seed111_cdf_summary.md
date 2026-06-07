# Standard ClassicalLSTM Quantile CDF Diagnostic

- run_dir: `experiments\runs\quantumlstm_frozen_standard_quantile_seed111_0306_100820`
- checkpoint: `model_epoch003.pt`
- period: `test`
- model: `quantumlstm`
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
- median_q50_nse: 0.719471
- median_q50_kge: 0.667134
- median_q50_mae: 0.436953
- median_q50_rmse: 1.287536
- median_mean_pinball: 0.112725
- fraction_q50_nse_gt_0: 0.994350
- fraction_q50_nse_gt_0_5: 0.870056
- fraction_q50_nse_gt_0_7: 0.555556

## Overall Physical-Space Summary

- finite_sample_count: 1939212
- mean_pinball: 0.136609
- q50_mae: 0.524321
- q50_rmse: 1.808661
- q50_bias: -0.176503
- q05_q95_coverage: 0.886166
- q10_q90_coverage: 0.776168
- q05_q95_coverage_error: 0.013834
- q10_q90_coverage_error: 0.023832
- q05_q95_width: 1.908649
- q10_q90_width: 1.388408
- crossing_rate: 0.000000
- pinball_q005: 0.053553
- pinball_q010: 0.096019
- pinball_q050: 0.262160
- pinball_q090: 0.162032
- pinball_q095: 0.109278

## Reliability

- q0.05: observed_fraction=0.032780, error=0.017220, pinball=0.053553
- q0.1: observed_fraction=0.052701, error=0.047299, pinball=0.096019
- q0.5: observed_fraction=0.349734, error=0.150266, pinball=0.262160
- q0.9: observed_fraction=0.828870, error=0.071130, pinball=0.162032
- q0.95: observed_fraction=0.918946, error=0.031054, pinball=0.109278

## Generated Files

- `experiments\results\standard_quantile_quantum\test\quantumlstm_frozen_standard_quantile_seed111_per_basin_metrics.csv`
- `experiments\results\standard_quantile_quantum\test\quantumlstm_frozen_standard_quantile_seed111_summary.csv`
- `experiments\results\standard_quantile_quantum\test\quantumlstm_frozen_standard_quantile_seed111_reliability.csv`
- `experiments\figures\standard_quantile_quantum\test\cdf_quantumlstm_frozen_standard_quantile_seed111_q50_nse.png`
- `experiments\figures\standard_quantile_quantum\test\cdf_quantumlstm_frozen_standard_quantile_seed111_q50_nse.pdf`
- `experiments\figures\standard_quantile_quantum\test\cdf_quantumlstm_frozen_standard_quantile_seed111_q50_kge.png`
- `experiments\figures\standard_quantile_quantum\test\cdf_quantumlstm_frozen_standard_quantile_seed111_q50_kge.pdf`
- `experiments\figures\standard_quantile_quantum\test\cdf_quantumlstm_frozen_standard_quantile_seed111_q50_mae.png`
- `experiments\figures\standard_quantile_quantum\test\cdf_quantumlstm_frozen_standard_quantile_seed111_q50_mae.pdf`
- `experiments\figures\standard_quantile_quantum\test\cdf_standard_cudalstm_vs_quantumlstm_frozen_standard_quantile_seed111_q50_nse.png`
- `experiments\figures\standard_quantile_quantum\test\cdf_standard_cudalstm_vs_quantumlstm_frozen_standard_quantile_seed111_q50_nse.pdf`
- `experiments\figures\standard_quantile_quantum\test\cdf_standard_cudalstm_vs_quantumlstm_frozen_standard_quantile_seed111_q50_kge.png`
- `experiments\figures\standard_quantile_quantum\test\cdf_standard_cudalstm_vs_quantumlstm_frozen_standard_quantile_seed111_q50_kge.pdf`
- `experiments\figures\standard_quantile_quantum\test\cdf_standard_cudalstm_vs_quantumlstm_frozen_standard_quantile_seed111_q50_mae.png`
- `experiments\figures\standard_quantile_quantum\test\cdf_standard_cudalstm_vs_quantumlstm_frozen_standard_quantile_seed111_q50_mae.pdf`
