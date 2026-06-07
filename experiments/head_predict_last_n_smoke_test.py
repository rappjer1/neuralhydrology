from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from evaluate_quantile_runs import _compute_metrics
from neuralhydrology.modelzoo import get_model
from neuralhydrology.training import get_loss_obj
from neuralhydrology.utils.config import Config


def _config_text(model: str, freeze_quantum_layer: bool = False) -> str:
    return f"""model: {model}
head: regression
target_variables:
  - QObs(mm/d)
dynamic_inputs:
  - prcp(mm/day)
hidden_size: 8
output_dropout: 0.0
initial_forget_bias: 0.0
quantiles:
  - 0.05
  - 0.1
  - 0.5
  - 0.9
  - 0.95
quantum_latent_dim: 4
quantum_n_qubits: 4
quantum_n_layers: 1
quantum_backend: default.qubit
quantum_shots: null
freeze_quantum_layer: {str(freeze_quantum_layer).lower()}
random_pair_feature_seed: 0
random_pair_feature_latent_dim: 4
random_pair_feature_n_features: 4
monotonic_quantiles: true
head_predict_last_n_only: true
predict_last_n: 2
loss: PinballLoss
optimizer: Adam
learning_rate:
  0: 1e-3
batch_size: 3
epochs: 1
"""


def _run_case(tmp_dir: Path, model_name: str, freeze_quantum_layer: bool = False) -> None:
    config_path = tmp_dir / f"{model_name}_{freeze_quantum_layer}.yml"
    config_path.write_text(_config_text(model_name, freeze_quantum_layer), encoding="utf-8")
    cfg = Config(config_path)

    model = get_model(cfg)
    loss_fn = get_loss_obj(cfg)
    data = {
        "x_d": {"prcp(mm/day)": torch.randn(3, 6, 1)},
        "y": torch.randn(3, 6, 1),
    }
    output = model(data)
    loss, _ = loss_fn(output, data)
    loss.backward()

    y_hat = output["y_hat"]
    if tuple(y_hat.shape) != (3, 2, 5):
        raise RuntimeError(f"{model_name} produced y_hat shape {tuple(y_hat.shape)}, expected (3, 2, 5).")
    if tuple(output["lstm_output"].shape) != (3, 6, 8):
        raise RuntimeError(f"{model_name} changed lstm_output shape to {tuple(output['lstm_output'].shape)}.")

    y_hat_quantiles = y_hat.reshape(3, 2, 1, 5)
    y = data["y"][:, -2:, :]
    metrics = _compute_metrics(y_hat_quantiles, y, cfg.quantiles, space="smoke")
    if metrics["crossing_rate"] != 0.0:
        raise RuntimeError(f"{model_name} crossing_rate={metrics['crossing_rate']}, expected 0.")
    if not torch.isfinite(loss):
        raise RuntimeError(f"{model_name} loss is not finite.")

    missing_grad = sum(1 for param in model.parameters() if param.requires_grad and param.grad is None)
    nan_grad = sum(1 for param in model.parameters()
                   if param.grad is not None and torch.isnan(param.grad).any().item())

    print(f"{model_name} freeze_quantum_layer={freeze_quantum_layer}")
    print(f"  y_hat shape: {y_hat.shape}")
    print(f"  lstm_output shape: {output['lstm_output'].shape}")
    print(f"  loss: {loss.item():.8f}")
    print(f"  crossing_rate: {metrics['crossing_rate']:.6f}")
    print(f"  finite_pair_count: {metrics['finite_pair_count']}")
    print(f"  missing-gradient params: {missing_grad}")
    print(f"  NaN-gradient params: {nan_grad}")


def main() -> None:
    torch.manual_seed(111)
    with TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        _run_case(tmp_dir, "classicallstm")
        _run_case(tmp_dir, "randompairfeaturelstm")
        _run_case(tmp_dir, "quantumlstm", freeze_quantum_layer=True)
        _run_case(tmp_dir, "quantumlstm", freeze_quantum_layer=False)


if __name__ == "__main__":
    main()
