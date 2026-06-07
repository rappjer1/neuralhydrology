# Standard CudaLSTM CDF Diagnostic

- run_dir: `experiments\runs\standard_cudalstm_camels_static_seed111_0206_202303`
- period: `validation`
- result_file: `experiments\runs\standard_cudalstm_camels_static_seed111_0206_202303\validation\model_epoch003\validation_results.p`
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
- median_nse: 0.695125
- mean_nse: -0.493321
- mean_nse_clipped_minus1_1: 0.636885
- median_kge: 0.691792
- median_mae: 0.459698
- fraction_nse_gt_0: 0.984877
- fraction_nse_gt_0_5: 0.816635
- fraction_nse_gt_0_7: 0.483932
- fraction_nse_lt_minus1: 0.005671
- fraction_nse_lt_minus10: 0.005671
- fraction_nse_lt_minus100: 0.003781
- nse_p5: 0.249514
- kge_p5: 0.131129
- nse_p25: 0.570509
- kge_p25: 0.540161
- nse_p50: 0.695125
- kge_p50: 0.691792
- nse_p75: 0.773883
- kge_p75: 0.782174
- nse_p95: 0.866138
- kge_p95: 0.867105

## Generated Files

- `experiments\results\standard_lstm_static\standard_lstm_seed111_per_basin_metrics.csv`
- `experiments\figures\standard_lstm_static\cdf_standard_lstm_nse.png`
- `experiments\figures\standard_lstm_static\cdf_standard_lstm_nse.pdf`
- `experiments\figures\standard_lstm_static\cdf_standard_lstm_kge.png`
- `experiments\figures\standard_lstm_static\cdf_standard_lstm_kge.pdf`
- `experiments\figures\standard_lstm_static\cdf_standard_lstm_mae.png`
- `experiments\figures\standard_lstm_static\cdf_standard_lstm_mae.pdf`
- `experiments\figures\standard_lstm_static\cdf_nse_standard_vs_quantile_diagnostics.png`
- `experiments\figures\standard_lstm_static\cdf_nse_standard_vs_quantile_diagnostics.pdf`
