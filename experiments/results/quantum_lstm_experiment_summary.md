# QuantumLSTM Experimental Summary

Branch: `quantum-uncertainty-head`

This branch added and tested a minimal quantum uncertainty head inside NeuralHydrology. The experiments are controlled, bounded CAMELS-US runs intended for implementation and signal checks; they are not a full benchmark.

## What Was Implemented

- `QuantumLSTM`: an LSTM model with a PennyLane variational quantum feature head.
- `ClassicalLSTM`: a parameter-matched classical control with the same LSTM and output interface.
- `PinballLoss`: quantile loss for outputs shaped `[batch, sequence, n_targets * n_quantiles]`.
- Monotonic quantile transform: optional `monotonic_quantiles: true` output transform using positive cumulative increments to prevent crossing.
- Quantile-aware evaluator: experimental validation script that preserves quantile columns and evaluates both normalized and inverse-transformed physical-space metrics.
- Frozen quantum ablation: optional `freeze_quantum_layer: true`, freezing only quantum circuit parameters while leaving projection, LSTM, and output head trainable.
- Quantum feature diagnostics: experimental script collecting `quantum_features`, feature statistics, correlations with errors/interval width/flow percentile, high-flow splits, and per-basin q50 MAE.

## What Was Verified

- CUDA training works with `device: cuda:0`.
- Quantile outputs are preserved as `[sample, time, target, quantile]`.
- `monotonic_quantiles: true` removes quantile crossings in tested runs.
- Physical-space validation works in `QObs(mm/d)` using the saved `train_data` scaler.
- Parameter counts are matched between trainable `quantumlstm` and `classicallstm`:
  - Controlled runs: `17,769` trainable parameters each.
  - Frozen quantum ablation: `17,769` total, `17,757` trainable, `12` frozen quantum parameters.
- The full-CAMELS bounded setup used `674` locally available basins with both Daymet forcing and streamflow files.

## Main Results

### 50-Basin Controlled Setup

- Seeds: `111`, `222`, `333`
- Hidden size: `64`
- Epochs: `20`
- Batch size: `2`
- `max_updates_per_epoch: 20`
- Loss: `PinballLoss`
- Quantiles: `[0.05, 0.1, 0.5, 0.9, 0.95]`
- `monotonic_quantiles: true`

Physical-space validation summary across three seeds:

| model | mean pinball | q50 MAE | high-flow mean pinball |
| --- | ---: | ---: | ---: |
| `classicallstm` | `0.194198 +/- 0.002322` | `0.669845 +/- 0.002082` | `0.980475 +/- 0.052955` |
| `quantumlstm` | `0.207520 +/- 0.017588` | `0.741427 +/- 0.093362` | `1.015035 +/- 0.158025` |
| `quantumlstm_frozen` | `0.205442 +/- 0.013556` | `0.724212 +/- 0.060847` | `1.013101 +/- 0.146849` |

Observed patterns:

- The classical matched control outperformed trainable QuantumLSTM overall across all three seeds.
- Frozen quantum slightly outperformed trainable quantum on aggregate.
- The earlier one-seed high-flow benefit did not persist across seeds.
- Trainable quantum had higher seed sensitivity, especially at seed `222`.
- Quantum features were strongly correlated with interval width, but diagnostics did not show feature collapse or saturation.

### Full-CAMELS Bounded Setup

Full-CAMELS bounded setup:

- Available basins: `674`
- Seeds: `111`, `222`, `333`
- Models: `classicallstm`, `quantumlstm`, `quantumlstm_frozen`
- Hidden size: `64`
- Epochs: `20`
- Batch size: `2`
- `max_updates_per_epoch: 100`
- Sequence length: `30`
- `predict_last_n: 1`
- Loss: `PinballLoss`
- Quantiles: `[0.05, 0.1, 0.5, 0.9, 0.95]`
- `monotonic_quantiles: true`
- Device: `cuda:0`

Parameter counts:

| model | total parameters | trainable parameters | frozen parameters |
| --- | ---: | ---: | ---: |
| `classicallstm` | `17,769` | `17,769` | `0` |
| `quantumlstm` | `17,769` | `17,769` | `0` |
| `quantumlstm_frozen` | `17,769` | `17,757` | `12` |

Training runtimes:

| model | seed 111 | seed 222 | seed 333 |
| --- | ---: | ---: | ---: |
| `classicallstm` | `62.96 s` | `52.95 s` | `52.32 s` |
| `quantumlstm` | `82.00 s` | `82.15 s` | `83.34 s` |
| `quantumlstm_frozen` | `74.07 s` | `75.91 s` | `75.25 s` |

Physical-space validation summary across three seeds:

| model | mean pinball | q50 MAE | q05-q95 coverage | q10-q90 coverage | q05-q95 width | q10-q90 width | high-flow q05-q95 coverage | high-flow q50 MAE | high-flow mean pinball |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `classicallstm` | `0.219666 +/- 0.018052` | `0.778993 +/- 0.058268` | `0.964242 +/- 0.002532` | `0.852580 +/- 0.009086` | `3.392250 +/- 0.265974` | `2.077310 +/- 0.085505` | `0.765073 +/- 0.054942` | `4.658539 +/- 0.407550` | `1.336292 +/- 0.139821` |
| `quantumlstm` | `0.227430 +/- 0.003921` | `0.843366 +/- 0.016729` | `0.940635 +/- 0.024607` | `0.819400 +/- 0.059367` | `3.340485 +/- 0.343375` | `2.094545 +/- 0.167348` | `0.724537 +/- 0.124650` | `4.867959 +/- 0.705676` | `1.361490 +/- 0.195791` |
| `quantumlstm_frozen` | `0.225940 +/- 0.006686` | `0.833069 +/- 0.041858` | `0.953318 +/- 0.025713` | `0.853759 +/- 0.050872` | `3.518013 +/- 0.287287` | `2.197852 +/- 0.206402` | `0.764804 +/- 0.103946` | `4.885040 +/- 0.754201` | `1.345443 +/- 0.191503` |

Full-CAMELS observed patterns:

- The full-CAMELS bounded experiment confirms the 50-basin pattern.
- `classicallstm` remains best overall on mean pinball and q50 MAE.
- `quantumlstm_frozen` beats trainable `quantumlstm` overall.
- The trainable quantum high-flow signal seen in seed `111` does not persist across seeds.
- On aggregate, `classicallstm` has the best high-flow mean pinball, and high-flow q05-q95 coverage is effectively tied between `classicallstm` and `quantumlstm_frozen`.

## Interpretation

The implementation is viable: the model trains on CUDA, preserves quantile outputs, supports strict configs, and evaluates correctly in physical units.

The current quantum circuit formulation is not useful as trained in these controlled setups. There is no evidence of quantum advantage. The frozen quantum result suggests that training the current circuit parameters does not add value over a fixed random nonlinear quantum feature transform.

Further work should focus on diagnostics and alternative formulations rather than scaling this exact model further.

## Next Possible Experiments

- Random Fourier feature baseline.
- Larger classical MLP head with comparable or slightly larger capacity.
- Quantum feature entropy and regime diagnostics.
- Alternate circuit initialization.
- Train only output layer vs train projection plus output layer.
- Compare against NeuralHydrology built-in probabilistic heads.
