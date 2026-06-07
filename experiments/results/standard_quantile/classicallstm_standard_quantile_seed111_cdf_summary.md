# Standard ClassicalLSTM Quantile CDF Diagnostic

- run_dir: `experiments\runs\classicallstm_standard_quantile_seed111_0206_212710`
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
- median_q50_nse: 0.689520
- median_q50_kge: 0.617705
- median_q50_mae: 0.396030
- median_q50_rmse: 1.164165
- median_mean_pinball: 0.105068
- fraction_q50_nse_gt_0: 0.986767
- fraction_q50_nse_gt_0_5: 0.822306
- fraction_q50_nse_gt_0_7: 0.487713

## Overall Physical-Space Summary

- finite_sample_count: 1606135
- mean_pinball: 0.136930
- q50_mae: 0.510391
- q50_rmse: 1.734193
- q50_bias: -0.162342
- q05_q95_coverage: 0.825984
- q10_q90_coverage: 0.749546
- q05_q95_coverage_error: 0.074016
- q10_q90_coverage_error: 0.050454
- q05_q95_width: 1.712350
- q10_q90_width: 1.261212
- crossing_rate: 0.000000
- pinball_q005: 0.057130
- pinball_q010: 0.097960
- pinball_q050: 0.255196
- pinball_q090: 0.162386
- pinball_q095: 0.111979

## Reliability

- q0.05: observed_fraction=0.104362, error=0.054362, pinball=0.057130
- q0.1: observed_fraction=0.127157, error=0.027157, pinball=0.097960
- q0.5: observed_fraction=0.517274, error=0.017274, pinball=0.255196
- q0.9: observed_fraction=0.876702, error=0.023298, pinball=0.162386
- q0.95: observed_fraction=0.930345, error=0.019655, pinball=0.111979

## Generated Files

- `experiments\results\standard_quantile\classicallstm_standard_quantile_seed111_per_basin_metrics.csv`
- `experiments\results\standard_quantile\classicallstm_standard_quantile_seed111_summary.csv`
- `experiments\results\standard_quantile\classicallstm_standard_quantile_seed111_reliability.csv`
- `experiments\figures\standard_quantile\cdf_classicallstm_standard_quantile_q50_nse.png`
- `experiments\figures\standard_quantile\cdf_classicallstm_standard_quantile_q50_nse.pdf`
- `experiments\figures\standard_quantile\cdf_classicallstm_standard_quantile_q50_kge.png`
- `experiments\figures\standard_quantile\cdf_classicallstm_standard_quantile_q50_kge.pdf`
- `experiments\figures\standard_quantile\cdf_classicallstm_standard_quantile_q50_mae.png`
- `experiments\figures\standard_quantile\cdf_classicallstm_standard_quantile_q50_mae.pdf`
- `experiments\figures\standard_quantile\cdf_standard_cudalstm_vs_classical_quantile_q50_nse.png`
- `experiments\figures\standard_quantile\cdf_standard_cudalstm_vs_classical_quantile_q50_nse.pdf`
- `experiments\figures\standard_quantile\cdf_standard_cudalstm_vs_classical_quantile_q50_kge.png`
- `experiments\figures\standard_quantile\cdf_standard_cudalstm_vs_classical_quantile_q50_kge.pdf`
- `experiments\figures\standard_quantile\cdf_standard_cudalstm_vs_classical_quantile_q50_mae.png`
- `experiments\figures\standard_quantile\cdf_standard_cudalstm_vs_classical_quantile_q50_mae.pdf`
