# Standard ClassicalLSTM Quantile CDF Diagnostic

- run_dir: `experiments\runs\classicallstm_standard_quantile_lastn_seed111_0406_095513`
- checkpoint: `model_epoch003.pt`
- period: `validation`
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
- skipped_count: 2
- q50_nse_valid_count: 529
- median_q50_nse: 0.709469
- median_q50_kge: 0.663369
- median_q50_mae: 0.398370
- median_q50_rmse: 1.131787
- median_mean_pinball: 0.104524
- fraction_q50_nse_gt_0: 0.982987
- fraction_q50_nse_gt_0_5: 0.843100
- fraction_q50_nse_gt_0_7: 0.512287

## Overall Physical-Space Summary

- finite_sample_count: 1606135
- mean_pinball: 0.134149
- q50_mae: 0.506144
- q50_rmse: 1.700247
- q50_bias: -0.111284
- q05_q95_coverage: 0.780655
- q10_q90_coverage: 0.712847
- q05_q95_coverage_error: 0.119345
- q10_q90_coverage_error: 0.087153
- q05_q95_width: 1.796564
- q10_q90_width: 1.336067
- crossing_rate: 0.000000
- pinball_q005: 0.056059
- pinball_q010: 0.096724
- pinball_q050: 0.253072
- pinball_q090: 0.157379
- pinball_q095: 0.107511

## Reliability

- q0.05: observed_fraction=0.166380, error=0.116380, pinball=0.056059
- q0.1: observed_fraction=0.188992, error=0.088992, pinball=0.096724
- q0.5: observed_fraction=0.574018, error=0.074018, pinball=0.253072
- q0.9: observed_fraction=0.901838, error=0.001838, pinball=0.157379
- q0.95: observed_fraction=0.947034, error=0.002966, pinball=0.107511

## Generated Files

- `experiments\results\standard_quantile_lastn\classicallstm_standard_quantile_lastn_seed111_per_basin_metrics.csv`
- `experiments\results\standard_quantile_lastn\classicallstm_standard_quantile_lastn_seed111_summary.csv`
- `experiments\results\standard_quantile_lastn\classicallstm_standard_quantile_lastn_seed111_reliability.csv`
- `experiments\figures\standard_quantile_lastn\cdf_classicallstm_standard_quantile_lastn_seed111_q50_nse.png`
- `experiments\figures\standard_quantile_lastn\cdf_classicallstm_standard_quantile_lastn_seed111_q50_nse.pdf`
- `experiments\figures\standard_quantile_lastn\cdf_classicallstm_standard_quantile_lastn_seed111_q50_kge.png`
- `experiments\figures\standard_quantile_lastn\cdf_classicallstm_standard_quantile_lastn_seed111_q50_kge.pdf`
- `experiments\figures\standard_quantile_lastn\cdf_classicallstm_standard_quantile_lastn_seed111_q50_mae.png`
- `experiments\figures\standard_quantile_lastn\cdf_classicallstm_standard_quantile_lastn_seed111_q50_mae.pdf`
- `experiments\figures\standard_quantile_lastn\cdf_standard_cudalstm_vs_classicallstm_standard_quantile_lastn_seed111_q50_nse.png`
- `experiments\figures\standard_quantile_lastn\cdf_standard_cudalstm_vs_classicallstm_standard_quantile_lastn_seed111_q50_nse.pdf`
- `experiments\figures\standard_quantile_lastn\cdf_standard_cudalstm_vs_classicallstm_standard_quantile_lastn_seed111_q50_kge.png`
- `experiments\figures\standard_quantile_lastn\cdf_standard_cudalstm_vs_classicallstm_standard_quantile_lastn_seed111_q50_kge.pdf`
- `experiments\figures\standard_quantile_lastn\cdf_standard_cudalstm_vs_classicallstm_standard_quantile_lastn_seed111_q50_mae.png`
- `experiments\figures\standard_quantile_lastn\cdf_standard_cudalstm_vs_classicallstm_standard_quantile_lastn_seed111_q50_mae.pdf`
