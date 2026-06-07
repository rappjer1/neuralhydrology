# Standard ClassicalLSTM Quantile CDF Diagnostic

- run_dir: `experiments\runs\quantumlstm_standard_quantile_seed111_0306_110321`
- checkpoint: `model_epoch003.pt`
- period: `validation`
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
- skipped_count: 2
- q50_nse_valid_count: 529
- median_q50_nse: 0.696483
- median_q50_kge: 0.628195
- median_q50_mae: 0.408321
- median_q50_rmse: 1.153889
- median_mean_pinball: 0.107066
- fraction_q50_nse_gt_0: 0.982987
- fraction_q50_nse_gt_0_5: 0.805293
- fraction_q50_nse_gt_0_7: 0.485822

## Overall Physical-Space Summary

- finite_sample_count: 1606135
- mean_pinball: 0.141157
- q50_mae: 0.531850
- q50_rmse: 1.792773
- q50_bias: -0.150617
- q05_q95_coverage: 0.865512
- q10_q90_coverage: 0.757362
- q05_q95_coverage_error: 0.034488
- q10_q90_coverage_error: 0.042638
- q05_q95_width: 1.752217
- q10_q90_width: 1.261689
- crossing_rate: 0.000000
- pinball_q005: 0.057421
- pinball_q010: 0.104860
- pinball_q050: 0.265925
- pinball_q090: 0.165315
- pinball_q095: 0.112262

## Reliability

- q0.05: observed_fraction=0.039906, error=0.010094, pinball=0.057421
- q0.1: observed_fraction=0.063676, error=0.036324, pinball=0.104860
- q0.5: observed_fraction=0.388472, error=0.111528, pinball=0.265925
- q0.9: observed_fraction=0.821038, error=0.078962, pinball=0.165315
- q0.95: observed_fraction=0.905418, error=0.044582, pinball=0.112262

## Generated Files

- `experiments\results\standard_quantile_quantum\quantumlstm_standard_quantile_seed111_per_basin_metrics.csv`
- `experiments\results\standard_quantile_quantum\quantumlstm_standard_quantile_seed111_summary.csv`
- `experiments\results\standard_quantile_quantum\quantumlstm_standard_quantile_seed111_reliability.csv`
- `experiments\figures\standard_quantile_quantum\cdf_quantumlstm_standard_quantile_seed111_q50_nse.png`
- `experiments\figures\standard_quantile_quantum\cdf_quantumlstm_standard_quantile_seed111_q50_nse.pdf`
- `experiments\figures\standard_quantile_quantum\cdf_quantumlstm_standard_quantile_seed111_q50_kge.png`
- `experiments\figures\standard_quantile_quantum\cdf_quantumlstm_standard_quantile_seed111_q50_kge.pdf`
- `experiments\figures\standard_quantile_quantum\cdf_quantumlstm_standard_quantile_seed111_q50_mae.png`
- `experiments\figures\standard_quantile_quantum\cdf_quantumlstm_standard_quantile_seed111_q50_mae.pdf`
- `experiments\figures\standard_quantile_quantum\cdf_standard_cudalstm_vs_quantumlstm_standard_quantile_seed111_q50_nse.png`
- `experiments\figures\standard_quantile_quantum\cdf_standard_cudalstm_vs_quantumlstm_standard_quantile_seed111_q50_nse.pdf`
- `experiments\figures\standard_quantile_quantum\cdf_standard_cudalstm_vs_quantumlstm_standard_quantile_seed111_q50_kge.png`
- `experiments\figures\standard_quantile_quantum\cdf_standard_cudalstm_vs_quantumlstm_standard_quantile_seed111_q50_kge.pdf`
- `experiments\figures\standard_quantile_quantum\cdf_standard_cudalstm_vs_quantumlstm_standard_quantile_seed111_q50_mae.png`
- `experiments\figures\standard_quantile_quantum\cdf_standard_cudalstm_vs_quantumlstm_standard_quantile_seed111_q50_mae.pdf`
