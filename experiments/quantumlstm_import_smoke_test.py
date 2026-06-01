from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from neuralhydrology.modelzoo import get_model
from neuralhydrology.modelzoo.quantum_head import QuantumQuantileHead
from neuralhydrology.modelzoo.quantum_layers import VariationalQuantumLayer
from neuralhydrology.modelzoo.quantumlstm import QuantumLSTM
from neuralhydrology.utils.config import Config


def main() -> None:
    config_text = """model: quantumlstm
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
quantum_n_layers: 2
quantum_backend: default.qubit
quantum_shots: null
"""

    with TemporaryDirectory() as tmp_dir:
        config_path = Path(tmp_dir) / "quantumlstm.yml"
        config_path.write_text(config_text, encoding="utf-8")
        cfg = Config(config_path)

        model = get_model(cfg)
        if not isinstance(model, QuantumLSTM):
            raise RuntimeError(f"Expected QuantumLSTM from get_model, got {type(model).__name__}.")

        data = {"x_d": {"precipitation": torch.randn(2, 3, 1)}}
        output = model(data)

    print(f"QuantumLSTM import: {QuantumLSTM.__name__}")
    print(f"QuantumQuantileHead import: {QuantumQuantileHead.__name__}")
    print(f"VariationalQuantumLayer import: {VariationalQuantumLayer.__name__}")
    print("strict Config dev_mode: False")
    print(f"get_model resolved: {model.__class__.__name__}")
    print(f"y_hat shape: {output['y_hat'].shape}")
    print(f"quantum_features shape: {output['quantum_features'].shape}")
    print(f"h_n shape: {output['h_n'].shape}")
    print(f"c_n shape: {output['c_n'].shape}")


if __name__ == "__main__":
    main()
