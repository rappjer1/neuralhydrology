from pathlib import Path
from tempfile import TemporaryDirectory

from neuralhydrology.modelzoo import get_model
from neuralhydrology.utils.config import Config


CONFIG_TEMPLATE = """model: quantumlstm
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
freeze_quantum_layer: {freeze_quantum_layer}
"""


def _build_model(freeze_quantum_layer: bool):
    with TemporaryDirectory() as tmp_dir:
        config_path = Path(tmp_dir) / "quantumlstm.yml"
        config_path.write_text(CONFIG_TEMPLATE.format(freeze_quantum_layer=str(freeze_quantum_layer).lower()),
                               encoding="utf-8")
        return get_model(Config(config_path))


def _requires_grad_state(parameters) -> list[bool]:
    return [parameter.requires_grad for parameter in parameters]


def main() -> None:
    trainable_model = _build_model(freeze_quantum_layer=False)
    frozen_model = _build_model(freeze_quantum_layer=True)

    trainable_quantum = _requires_grad_state(trainable_model.head.quantum_layer.parameters())
    frozen_quantum = _requires_grad_state(frozen_model.head.quantum_layer.parameters())
    frozen_output = _requires_grad_state(frozen_model.head.output_layer.parameters())

    if not all(trainable_quantum):
        raise RuntimeError("Expected freeze_quantum_layer=false quantum parameters to require gradients.")
    if any(frozen_quantum):
        raise RuntimeError("Expected freeze_quantum_layer=true quantum parameters to be frozen.")
    if not all(frozen_output):
        raise RuntimeError("Expected output head parameters to remain trainable when quantum layer is frozen.")

    print(f"freeze_quantum_layer false quantum params require_grad: {trainable_quantum}")
    print(f"freeze_quantum_layer true quantum params require_grad: {frozen_quantum}")
    print(f"freeze_quantum_layer true output head params require_grad: {frozen_output}")


if __name__ == "__main__":
    main()
