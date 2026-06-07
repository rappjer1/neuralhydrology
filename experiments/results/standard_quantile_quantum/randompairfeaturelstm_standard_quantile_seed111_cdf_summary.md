# Standard ClassicalLSTM Quantile CDF Diagnostic

- run_dir: `experiments\runs\randompairfeaturelstm_standard_quantile_seed111_0306_103829`
- checkpoint: `model_epoch003.pt`
- period: `validation`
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
- skipped_count: 2
- q50_nse_valid_count: 529
- median_q50_nse: 0.663031
- median_q50_kge: 0.529335
- median_q50_mae: 0.449818
- median_q50_rmse: 1.231409
- median_mean_pinball: 0.117584
- fraction_q50_nse_gt_0: 0.981096
- fraction_q50_nse_gt_0_5: 0.767486
- fraction_q50_nse_gt_0_7: 0.419660

## Overall Physical-Space Summary

- finite_sample_count: 1606135
- mean_pinball: 0.144788
- q50_mae: 0.543175
- q50_rmse: 1.752393
- q50_bias: -0.271211
- q05_q95_coverage: 0.852931
- q10_q90_coverage: 0.741547
- q05_q95_coverage_error: 0.047069
- q10_q90_coverage_error: 0.058453
- q05_q95_width: 1.666856
- q10_q90_width: 1.201112
- crossing_rate: 0.000000
- pinball_q005: 0.055470
- pinball_q010: 0.099237
- pinball_q050: 0.271587
- pinball_q090: 0.177035
- pinball_q095: 0.120611

## Reliability

- q0.05: observed_fraction=0.027900, error=0.022100, pinball=0.055470
- q0.1: observed_fraction=0.045077, error=0.054923, pinball=0.099237
- q0.5: observed_fraction=0.292629, error=0.207371, pinball=0.271587
- q0.9: observed_fraction=0.786624, error=0.113376, pinball=0.177035
- q0.95: observed_fraction=0.880831, error=0.069169, pinball=0.120611

## Generated Files

- `experiments\results\standard_quantile_quantum\randompairfeaturelstm_standard_quantile_seed111_per_basin_metrics.csv`
- `experiments\results\standard_quantile_quantum\randompairfeaturelstm_standard_quantile_seed111_summary.csv`
- `experiments\results\standard_quantile_quantum\randompairfeaturelstm_standard_quantile_seed111_reliability.csv`
- `experiments\figures\standard_quantile_quantum\cdf_randompairfeaturelstm_standard_quantile_seed111_q50_nse.png`
- `experiments\figures\standard_quantile_quantum\cdf_randompairfeaturelstm_standard_quantile_seed111_q50_nse.pdf`
- `experiments\figures\standard_quantile_quantum\cdf_randompairfeaturelstm_standard_quantile_seed111_q50_kge.png`
- `experiments\figures\standard_quantile_quantum\cdf_randompairfeaturelstm_standard_quantile_seed111_q50_kge.pdf`
- `experiments\figures\standard_quantile_quantum\cdf_randompairfeaturelstm_standard_quantile_seed111_q50_mae.png`
- `experiments\figures\standard_quantile_quantum\cdf_randompairfeaturelstm_standard_quantile_seed111_q50_mae.pdf`
- `experiments\figures\standard_quantile_quantum\cdf_standard_cudalstm_vs_randompairfeaturelstm_standard_quantile_seed111_q50_nse.png`
- `experiments\figures\standard_quantile_quantum\cdf_standard_cudalstm_vs_randompairfeaturelstm_standard_quantile_seed111_q50_nse.pdf`
- `experiments\figures\standard_quantile_quantum\cdf_standard_cudalstm_vs_randompairfeaturelstm_standard_quantile_seed111_q50_kge.png`
- `experiments\figures\standard_quantile_quantum\cdf_standard_cudalstm_vs_randompairfeaturelstm_standard_quantile_seed111_q50_kge.pdf`
- `experiments\figures\standard_quantile_quantum\cdf_standard_cudalstm_vs_randompairfeaturelstm_standard_quantile_seed111_q50_mae.png`
- `experiments\figures\standard_quantile_quantum\cdf_standard_cudalstm_vs_randompairfeaturelstm_standard_quantile_seed111_q50_mae.pdf`
