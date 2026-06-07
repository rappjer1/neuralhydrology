# Standard ClassicalLSTM Quantile CDF Diagnostic

- run_dir: `experiments\runs\quantumlstm_frozen_standard_quantile_seed111_0306_100820`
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
- median_q50_nse: 0.686670
- median_q50_kge: 0.607748
- median_q50_mae: 0.409162
- median_q50_rmse: 1.187500
- median_mean_pinball: 0.107291
- fraction_q50_nse_gt_0: 0.981096
- fraction_q50_nse_gt_0_5: 0.797732
- fraction_q50_nse_gt_0_7: 0.466919

## Overall Physical-Space Summary

- finite_sample_count: 1606135
- mean_pinball: 0.140533
- q50_mae: 0.533236
- q50_rmse: 1.765486
- q50_bias: -0.179132
- q05_q95_coverage: 0.866083
- q10_q90_coverage: 0.746632
- q05_q95_coverage_error: 0.033917
- q10_q90_coverage_error: 0.053368
- q05_q95_width: 1.734784
- q10_q90_width: 1.266064
- crossing_rate: 0.000000
- pinball_q005: 0.056867
- pinball_q010: 0.102792
- pinball_q050: 0.266618
- pinball_q090: 0.164968
- pinball_q095: 0.111423

## Reliability

- q0.05: observed_fraction=0.033661, error=0.016339, pinball=0.056867
- q0.1: observed_fraction=0.051559, error=0.048441, pinball=0.102792
- q0.5: observed_fraction=0.316118, error=0.183882, pinball=0.266618
- q0.9: observed_fraction=0.798191, error=0.101809, pinball=0.164968
- q0.95: observed_fraction=0.899744, error=0.050256, pinball=0.111423

## Generated Files

- `experiments\results\standard_quantile_quantum\quantumlstm_frozen_standard_quantile_seed111_per_basin_metrics.csv`
- `experiments\results\standard_quantile_quantum\quantumlstm_frozen_standard_quantile_seed111_summary.csv`
- `experiments\results\standard_quantile_quantum\quantumlstm_frozen_standard_quantile_seed111_reliability.csv`
- `experiments\figures\standard_quantile_quantum\cdf_quantumlstm_frozen_standard_quantile_seed111_q50_nse.png`
- `experiments\figures\standard_quantile_quantum\cdf_quantumlstm_frozen_standard_quantile_seed111_q50_nse.pdf`
- `experiments\figures\standard_quantile_quantum\cdf_quantumlstm_frozen_standard_quantile_seed111_q50_kge.png`
- `experiments\figures\standard_quantile_quantum\cdf_quantumlstm_frozen_standard_quantile_seed111_q50_kge.pdf`
- `experiments\figures\standard_quantile_quantum\cdf_quantumlstm_frozen_standard_quantile_seed111_q50_mae.png`
- `experiments\figures\standard_quantile_quantum\cdf_quantumlstm_frozen_standard_quantile_seed111_q50_mae.pdf`
- `experiments\figures\standard_quantile_quantum\cdf_standard_cudalstm_vs_quantumlstm_frozen_standard_quantile_seed111_q50_nse.png`
- `experiments\figures\standard_quantile_quantum\cdf_standard_cudalstm_vs_quantumlstm_frozen_standard_quantile_seed111_q50_nse.pdf`
- `experiments\figures\standard_quantile_quantum\cdf_standard_cudalstm_vs_quantumlstm_frozen_standard_quantile_seed111_q50_kge.png`
- `experiments\figures\standard_quantile_quantum\cdf_standard_cudalstm_vs_quantumlstm_frozen_standard_quantile_seed111_q50_kge.pdf`
- `experiments\figures\standard_quantile_quantum\cdf_standard_cudalstm_vs_quantumlstm_frozen_standard_quantile_seed111_q50_mae.png`
- `experiments\figures\standard_quantile_quantum\cdf_standard_cudalstm_vs_quantumlstm_frozen_standard_quantile_seed111_q50_mae.pdf`
