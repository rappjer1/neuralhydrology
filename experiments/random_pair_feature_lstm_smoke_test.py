from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from neuralhydrology.modelzoo import get_model
from neuralhydrology.modelzoo.randompairfeaturelstm import RandomPairFeatureLSTM
from neuralhydrology.utils.config import Config


def _crossing_rate(y_hat: torch.Tensor, n_targets: int, n_quantiles: int) -> float:
    y_hat = y_hat.reshape(y_hat.shape[0], y_hat.shape[1], n_targets, n_quantiles)
    violations = y_hat[..., :-1] > y_hat[..., 1:]
    return float(violations.float().mean())


def _parameter_counts(model: torch.nn.Module) -> tuple[int, int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total, trainable, total - trainable


def main() -> None:
    config_text = """model: randompairfeaturelstm
head: quantile
target_variables:
  - streamflow
dynamic_inputs:
  - precipitation
hidden_size: 64
output_dropout: 0.0
initial_forget_bias: 0.0
quantiles:
  - 0.05
  - 0.1
  - 0.5
  - 0.9
  - 0.95
random_pair_feature_seed: 0
random_pair_feature_latent_dim: 4
random_pair_feature_n_features: 4
monotonic_quantiles: true
"""

    with TemporaryDirectory() as tmp_dir:
        config_path = Path(tmp_dir) / "randompairfeaturelstm.yml"
        config_path.write_text(config_text, encoding="utf-8")
        cfg = Config(config_path)
        model = get_model(cfg)

    if not isinstance(model, RandomPairFeatureLSTM):
        raise RuntimeError(f"Expected RandomPairFeatureLSTM from get_model, got {type(model).__name__}.")

    data = {"x_d": {"precipitation": torch.randn(2, 3, 1)}}
    output = model(data)

    random_requires_grad = [parameter.requires_grad for parameter in model.head.random_feature_layer.parameters()]
    projection_requires_grad = [parameter.requires_grad for parameter in model.head.projection.parameters()]
    output_requires_grad = [parameter.requires_grad for parameter in model.head.output_layer.parameters()]
    lstm_requires_grad = [parameter.requires_grad for parameter in model.lstm.parameters()]
    crossing_rate = _crossing_rate(output["y_hat"], n_targets=1, n_quantiles=len(cfg.quantiles))
    total, trainable, frozen = _parameter_counts(model)

    if output["y_hat"].shape != torch.Size([2, 3, 5]):
        raise RuntimeError(f"Unexpected y_hat shape: {output['y_hat'].shape}")
    if output["random_features"].shape != torch.Size([2, 3, 4]):
        raise RuntimeError(f"Unexpected random_features shape: {output['random_features'].shape}")
    if crossing_rate != 0.0:
        raise RuntimeError(f"Expected zero crossing rate, got {crossing_rate}.")
    if any(random_requires_grad):
        raise RuntimeError("Expected pairwise random feature parameters to be frozen.")
    if not all(projection_requires_grad + output_requires_grad + lstm_requires_grad):
        raise RuntimeError("Expected projection, output, and LSTM parameters to remain trainable.")
    if (total, trainable, frozen) != (17769, 17757, 12):
        raise RuntimeError(f"Unexpected parameter counts: total={total}, trainable={trainable}, frozen={frozen}.")

    print(f"get_model resolved: {model.__class__.__name__}")
    print(f"y_hat shape: {output['y_hat'].shape}")
    print(f"random_features shape: {output['random_features'].shape}")
    print(f"crossing rate: {crossing_rate:.6f}")
    print(f"pairwise random feature params require_grad: {random_requires_grad}")
    print(f"projection params require_grad: {projection_requires_grad}")
    print(f"output head params require_grad: {output_requires_grad}")
    print(f"lstm params require_grad all: {all(lstm_requires_grad)}")
    print(f"parameter counts: total={total}, trainable={trainable}, frozen={frozen}")


if __name__ == "__main__":
    main()
