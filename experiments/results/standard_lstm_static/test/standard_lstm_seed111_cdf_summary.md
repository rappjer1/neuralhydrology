# Standard CudaLSTM CDF Diagnostic

- run_dir: `experiments\runs\standard_cudalstm_camels_static_seed111_0206_202303`
- period: `test`
- result_file: `experiments\runs\standard_cudalstm_camels_static_seed111_0206_202303\test\model_epoch003\test_results.p`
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
- median_nse: 0.708059
- mean_nse: 0.675329
- mean_nse_clipped_minus1_1: 0.675329
- median_kge: 0.714425
- median_mae: 0.507000
- fraction_nse_gt_0: 0.994350
- fraction_nse_gt_0_5: 0.887006
- fraction_nse_gt_0_7: 0.521657
- fraction_nse_lt_minus1: 0.000000
- fraction_nse_lt_minus10: 0.000000
- fraction_nse_lt_minus100: 0.000000
- nse_p5: 0.309753
- kge_p5: 0.234332
- nse_p25: 0.616723
- kge_p25: 0.591173
- nse_p50: 0.708059
- kge_p50: 0.714425
- nse_p75: 0.786265
- kge_p75: 0.796956
- nse_p95: 0.878301
- kge_p95: 0.873825

## Generated Files

- `experiments\results\standard_lstm_static\test\standard_lstm_seed111_per_basin_metrics.csv`
- `experiments\figures\standard_lstm_static\test\cdf_standard_lstm_nse.png`
- `experiments\figures\standard_lstm_static\test\cdf_standard_lstm_nse.pdf`
- `experiments\figures\standard_lstm_static\test\cdf_standard_lstm_kge.png`
- `experiments\figures\standard_lstm_static\test\cdf_standard_lstm_kge.pdf`
- `experiments\figures\standard_lstm_static\test\cdf_standard_lstm_mae.png`
- `experiments\figures\standard_lstm_static\test\cdf_standard_lstm_mae.pdf`
