# Standard CudaLSTM CDF Diagnostic

- run_dir: `experiments\runs\standard_cudalstm_camels_seed111_0206_165956`
- period: `validation`
- result_file: `experiments\runs\standard_cudalstm_camels_seed111_0206_165956\validation\model_epoch003\validation_results.p`
- model: `cudalstm`
- head: `regression`
- loss: `NSE`
- hidden_size: `128`
- seq_length: `365`
- batch_size: `256`
- epochs: `3`
- max_updates_per_epoch: `None`

## Summary

- basin_count: 531
- skipped_count: 2
- nse_valid_count: 529
- kge_valid_count: 529
- median_nse: 0.546583
- mean_nse: -3.681732
- mean_nse_clipped_minus1_1: 0.490446
- median_kge: 0.477945
- median_mae: 0.553596
- fraction_nse_gt_0: 0.967864
- fraction_nse_gt_0_5: 0.582231
- fraction_nse_gt_0_7: 0.190926
- fraction_nse_lt_minus1: 0.015123
- fraction_nse_lt_minus10: 0.005671
- fraction_nse_lt_minus100: 0.003781
- nse_p5: 0.068977
- kge_p5: -0.041708
- nse_p25: 0.401690
- kge_p25: 0.300396
- nse_p50: 0.546583
- kge_p50: 0.477945
- nse_p75: 0.670642
- kge_p75: 0.629059
- nse_p95: 0.801069
- kge_p95: 0.802912

## Generated Files

- `experiments\results\standard_lstm\standard_lstm_seed111_per_basin_metrics.csv`
- `experiments\figures\standard_lstm\cdf_standard_lstm_nse.png`
- `experiments\figures\standard_lstm\cdf_standard_lstm_nse.pdf`
- `experiments\figures\standard_lstm\cdf_standard_lstm_kge.png`
- `experiments\figures\standard_lstm\cdf_standard_lstm_kge.pdf`
- `experiments\figures\standard_lstm\cdf_standard_lstm_mae.png`
- `experiments\figures\standard_lstm\cdf_standard_lstm_mae.pdf`
- `experiments\figures\standard_lstm\cdf_nse_standard_vs_quantile_diagnostics.png`
- `experiments\figures\standard_lstm\cdf_nse_standard_vs_quantile_diagnostics.pdf`
