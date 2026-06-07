# Standard ClassicalLSTM Quantile CDF Diagnostic

- run_dir: `experiments\runs\quantumlstm_standard_quantile_seed111_0306_110321`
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
- median_q50_nse: 0.715964
- median_q50_kge: 0.681835
- median_q50_mae: 0.439364
- median_q50_rmse: 1.286133
- median_mean_pinball: 0.115176
- fraction_q50_nse_gt_0: 0.992467
- fraction_q50_nse_gt_0_5: 0.871940
- fraction_q50_nse_gt_0_7: 0.546139

## Overall Physical-Space Summary

- finite_sample_count: 1939212
- mean_pinball: 0.138142
- q50_mae: 0.526837
- q50_rmse: 1.820711
- q50_bias: -0.162220
- q05_q95_coverage: 0.877855
- q10_q90_coverage: 0.772341
- q05_q95_coverage_error: 0.022145
- q10_q90_coverage_error: 0.027659
- q05_q95_width: 1.914166
- q10_q90_width: 1.374921
- crossing_rate: 0.000000
- pinball_q005: 0.053405
- pinball_q010: 0.095765
- pinball_q050: 0.263418
- pinball_q090: 0.165726
- pinball_q095: 0.112394

## Reliability

- q0.05: observed_fraction=0.038811, error=0.011189, pinball=0.053405
- q0.1: observed_fraction=0.065200, error=0.034800, pinball=0.095765
- q0.5: observed_fraction=0.413735, error=0.086265, pinball=0.263418
- q0.9: observed_fraction=0.837541, error=0.062459, pinball=0.165726
- q0.95: observed_fraction=0.916666, error=0.033334, pinball=0.112394

## Generated Files

- `experiments\results\standard_quantile_quantum\test\quantumlstm_standard_quantile_seed111_per_basin_metrics.csv`
- `experiments\results\standard_quantile_quantum\test\quantumlstm_standard_quantile_seed111_summary.csv`
- `experiments\results\standard_quantile_quantum\test\quantumlstm_standard_quantile_seed111_reliability.csv`
- `experiments\figures\standard_quantile_quantum\test\cdf_quantumlstm_standard_quantile_seed111_q50_nse.png`
- `experiments\figures\standard_quantile_quantum\test\cdf_quantumlstm_standard_quantile_seed111_q50_nse.pdf`
- `experiments\figures\standard_quantile_quantum\test\cdf_quantumlstm_standard_quantile_seed111_q50_kge.png`
- `experiments\figures\standard_quantile_quantum\test\cdf_quantumlstm_standard_quantile_seed111_q50_kge.pdf`
- `experiments\figures\standard_quantile_quantum\test\cdf_quantumlstm_standard_quantile_seed111_q50_mae.png`
- `experiments\figures\standard_quantile_quantum\test\cdf_quantumlstm_standard_quantile_seed111_q50_mae.pdf`
- `experiments\figures\standard_quantile_quantum\test\cdf_standard_cudalstm_vs_quantumlstm_standard_quantile_seed111_q50_nse.png`
- `experiments\figures\standard_quantile_quantum\test\cdf_standard_cudalstm_vs_quantumlstm_standard_quantile_seed111_q50_nse.pdf`
- `experiments\figures\standard_quantile_quantum\test\cdf_standard_cudalstm_vs_quantumlstm_standard_quantile_seed111_q50_kge.png`
- `experiments\figures\standard_quantile_quantum\test\cdf_standard_cudalstm_vs_quantumlstm_standard_quantile_seed111_q50_kge.pdf`
- `experiments\figures\standard_quantile_quantum\test\cdf_standard_cudalstm_vs_quantumlstm_standard_quantile_seed111_q50_mae.png`
- `experiments\figures\standard_quantile_quantum\test\cdf_standard_cudalstm_vs_quantumlstm_standard_quantile_seed111_q50_mae.pdf`
