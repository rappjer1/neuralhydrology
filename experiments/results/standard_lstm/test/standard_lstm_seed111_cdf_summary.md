# Standard CudaLSTM CDF Diagnostic

- run_dir: `experiments\runs\standard_cudalstm_camels_seed111_0206_165956`
- period: `test`
- result_file: `experiments\runs\standard_cudalstm_camels_seed111_0206_165956\test\model_epoch003\test_results.p`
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
- skipped_count: 0
- nse_valid_count: 531
- kge_valid_count: 531
- median_nse: 0.585099
- mean_nse: 0.512852
- mean_nse_clipped_minus1_1: 0.529828
- median_kge: 0.520633
- median_mae: 0.609565
- fraction_nse_gt_0: 0.973635
- fraction_nse_gt_0_5: 0.657250
- fraction_nse_gt_0_7: 0.229755
- fraction_nse_lt_minus1: 0.009416
- fraction_nse_lt_minus10: 0.000000
- fraction_nse_lt_minus100: 0.000000
- nse_p5: 0.084830
- kge_p5: 0.010965
- nse_p25: 0.442855
- kge_p25: 0.329895
- nse_p50: 0.585099
- kge_p50: 0.520633
- nse_p75: 0.690718
- kge_p75: 0.658800
- nse_p95: 0.812111
- kge_p95: 0.806962

## Generated Files

- `experiments\results\standard_lstm\test\standard_lstm_seed111_per_basin_metrics.csv`
- `experiments\figures\standard_lstm\test\cdf_standard_lstm_nse.png`
- `experiments\figures\standard_lstm\test\cdf_standard_lstm_nse.pdf`
- `experiments\figures\standard_lstm\test\cdf_standard_lstm_kge.png`
- `experiments\figures\standard_lstm\test\cdf_standard_lstm_kge.pdf`
- `experiments\figures\standard_lstm\test\cdf_standard_lstm_mae.png`
- `experiments\figures\standard_lstm\test\cdf_standard_lstm_mae.pdf`
