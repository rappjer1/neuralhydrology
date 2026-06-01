from typing import Dict, Sequence

import torch
import torch.nn as nn

from neuralhydrology.modelzoo.quantile_utils import monotonic_quantile_transform
from neuralhydrology.modelzoo.quantum_layers import VariationalQuantumLayer


class QuantumQuantileHead(nn.Module):
    """Quantile head that augments hidden states with variational quantum features."""

    def __init__(self,
                 n_in: int,
                 n_targets: int,
                 quantiles: Sequence[float],
                 latent_dim: int = 4,
                 n_qubits: int = 4,
                 n_quantum_layers: int = 2,
                 backend: str = "default.qubit",
                 shots=None,
                 dropout: float = 0.0,
                 monotonic_quantiles: bool = False,
                 freeze_quantum_layer: bool = False):
        super(QuantumQuantileHead, self).__init__()

        self.quantiles = list(quantiles)
        if len(self.quantiles) == 0:
            raise ValueError("quantiles must contain at least one value.")
        if n_in <= 0:
            raise ValueError(f"n_in must be positive, got {n_in}.")
        if n_targets <= 0:
            raise ValueError(f"n_targets must be positive, got {n_targets}.")

        self.n_in = n_in
        self.n_targets = n_targets
        self.n_quantiles = len(self.quantiles)
        self.latent_dim = latent_dim
        self.n_qubits = n_qubits
        self.monotonic_quantiles = monotonic_quantiles
        self.freeze_quantum_layer = freeze_quantum_layer

        self.projection = nn.Linear(n_in, latent_dim)
        self.quantum_layer = VariationalQuantumLayer(latent_dim=latent_dim,
                                                     n_qubits=n_qubits,
                                                     n_layers=n_quantum_layers,
                                                     backend=backend,
                                                     shots=shots)
        if self.freeze_quantum_layer:
            for parameter in self.quantum_layer.parameters():
                parameter.requires_grad = False
        self.dropout = nn.Dropout(p=dropout)
        self.output_layer = nn.Linear(n_in + n_qubits, n_targets * self.n_quantiles)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Perform a forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Hidden states of shape [batch, sequence, hidden_size].

        Returns
        -------
        Dict[str, torch.Tensor]
            Predictions under 'y_hat' and variational quantum features under 'quantum_features'.
        """
        if x.ndim != 3:
            raise ValueError(f"Expected input shape [batch, sequence, hidden_size], got {tuple(x.shape)}.")
        if x.shape[-1] != self.n_in:
            raise ValueError(f"Expected hidden_size={self.n_in}, got last dimension {x.shape[-1]}.")

        latent = self.projection(x)
        quantum_features = self.quantum_layer(latent)
        combined = torch.cat([x, quantum_features], dim=-1)
        y_hat = self.output_layer(self.dropout(combined))
        if self.monotonic_quantiles:
            y_hat = monotonic_quantile_transform(y_hat, n_targets=self.n_targets, n_quantiles=self.n_quantiles)

        return {"y_hat": y_hat, "quantum_features": quantum_features}
