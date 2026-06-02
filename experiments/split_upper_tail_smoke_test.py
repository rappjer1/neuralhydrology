from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from neuralhydrology.modelzoo import get_model
from neuralhydrology.modelzoo.splitupperclassicallstm import SplitUpperClassicalLSTM
from neuralhydrology.modelzoo.splitupperquantumfrozenlstm import SplitUpperQuantumFrozenLSTM
from neuralhydrology.modelzoo.splitupperrandompairfeaturelstm import SplitUpperRandomPairFeatureLSTM
from neuralhydrology.utils.config import Config


MODEL_CLASSES = {
    "splitupperclassicallstm": SplitUpperClassicalLSTM,
    "splitupperquantumfrozenlstm": SplitUpperQuantumFrozenLSTM,
    "splitupperrandompairfeaturelstm": SplitUpperRandomPairFeatureLSTM,
}


def _config_text(model_name: str) -> str:
    return f"""model: {model_name}
head: quantile
target_variables:
  - streamflow
dynamic_inputs:
  - precipitation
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
random_pair_feature_seed: 0
random_pair_feature_latent_dim: 4
random_pair_feature_n_features: 4
monotonic_quantiles: true
"""


def _crossing_rate(y_hat: torch.Tensor, n_targets: int, n_quantiles: int) -> float:
    y_hat = y_hat.reshape(y_hat.shape[0], y_hat.shape[1], n_targets, n_quantiles)
    violations = y_hat[..., :-1] > y_hat[..., 1:]
    return float(violations.float().mean())


def _parameter_counts(model: torch.nn.Module) -> tuple[int, int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total, trainable, total - trainable


def _requires_grad(module: torch.nn.Module | None) -> list[bool]:
    if module is None:
        return []
    return [parameter.requires_grad for parameter in module.parameters()]


def main() -> None:
    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        for model_name, expected_class in MODEL_CLASSES.items():
            config_path = tmp_path / f"{model_name}.yml"
            config_path.write_text(_config_text(model_name), encoding="utf-8")
            cfg = Config(config_path)
            model = get_model(cfg)
            if not isinstance(model, expected_class):
                raise RuntimeError(f"Expected {expected_class.__name__}, got {type(model).__name__}.")

            data = {"x_d": {"precipitation": torch.randn(2, 3, 1)}}
            output = model(data)
            crossing_rate = _crossing_rate(output["y_hat"], n_targets=1, n_quantiles=len(cfg.quantiles))
            total, trainable, frozen = _parameter_counts(model)

            if output["y_hat"].shape != torch.Size([2, 3, 5]):
                raise RuntimeError(f"{model_name}: unexpected y_hat shape {output['y_hat'].shape}.")
            if crossing_rate != 0.0:
                raise RuntimeError(f"{model_name}: expected zero crossing rate, got {crossing_rate}.")

            feature_requires_grad = _requires_grad(model.head.feature_layer)
            projection_requires_grad = _requires_grad(model.head.projection)
            lower_requires_grad = _requires_grad(model.head.lower_output_layer)
            upper_requires_grad = _requires_grad(model.head.upper_output_layer)
            lstm_requires_grad = _requires_grad(model.lstm)

            if model_name == "splitupperquantumfrozenlstm":
                if "quantum_features" not in output or output["quantum_features"].shape != torch.Size([2, 3, 4]):
                    raise RuntimeError("Expected quantum_features with shape [2, 3, 4].")
                if any(feature_requires_grad):
                    raise RuntimeError("Expected frozen quantum feature parameters.")
            if model_name == "splitupperrandompairfeaturelstm":
                if "random_features" not in output or output["random_features"].shape != torch.Size([2, 3, 4]):
                    raise RuntimeError("Expected random_features with shape [2, 3, 4].")
                if any(feature_requires_grad):
                    raise RuntimeError("Expected frozen pairwise random feature parameters.")
            if not all(lower_requires_grad + upper_requires_grad + lstm_requires_grad + projection_requires_grad):
                raise RuntimeError(f"{model_name}: expected trainable LSTM, projection, lower, and upper branches.")

            print(f"model: {model_name}")
            print(f"get_model resolved: {model.__class__.__name__}")
            print(f"y_hat shape: {output['y_hat'].shape}")
            if "quantum_features" in output:
                print(f"quantum_features shape: {output['quantum_features'].shape}")
            if "random_features" in output:
                print(f"random_features shape: {output['random_features'].shape}")
            print(f"crossing rate: {crossing_rate:.6f}")
            print(f"feature params require_grad: {feature_requires_grad}")
            print(f"projection params require_grad: {projection_requires_grad}")
            print(f"lower branch params require_grad: {lower_requires_grad}")
            print(f"upper branch params require_grad: {upper_requires_grad}")
            print(f"lstm params require_grad all: {all(lstm_requires_grad)}")
            print(f"parameter counts: total={total}, trainable={trainable}, frozen={frozen}")
            print()


if __name__ == "__main__":
    main()
