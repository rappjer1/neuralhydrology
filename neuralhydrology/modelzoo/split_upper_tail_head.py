from typing import Dict, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from neuralhydrology.modelzoo.quantum_layers import VariationalQuantumLayer
from neuralhydrology.modelzoo.random_feature_head import FixedPairwiseRandomFeatureLayer


EXPECTED_QUANTILES = [0.05, 0.1, 0.5, 0.9, 0.95]


def _validate_quantiles(quantiles: Sequence[float]) -> list[float]:
    quantiles = list(quantiles)
    if len(quantiles) != len(EXPECTED_QUANTILES):
        raise ValueError(f"Split upper-tail heads require quantiles {EXPECTED_QUANTILES}, got {quantiles}.")
    for expected, actual in zip(EXPECTED_QUANTILES, quantiles):
        if abs(expected - actual) > 1e-8:
            raise ValueError(f"Split upper-tail heads require quantiles {EXPECTED_QUANTILES}, got {quantiles}.")
    return quantiles


class SplitUpperTailQuantileHead(nn.Module):
    """Split quantile head with classical lower/common outputs and optional fixed upper-tail features."""

    def __init__(self,
                 n_in: int,
                 n_targets: int,
                 quantiles: Sequence[float],
                 feature_type: str = "classical",
                 latent_dim: int = 4,
                 n_features: int = 4,
                 random_seed: int = 0,
                 n_qubits: int = 4,
                 n_quantum_layers: int = 1,
                 backend: str = "default.qubit",
                 shots=None,
                 dropout: float = 0.0):
        super(SplitUpperTailQuantileHead, self).__init__()

        self.quantiles = _validate_quantiles(quantiles)
        if n_in <= 0:
            raise ValueError(f"n_in must be positive, got {n_in}.")
        if n_targets <= 0:
            raise ValueError(f"n_targets must be positive, got {n_targets}.")
        if feature_type not in {"classical", "quantum_frozen", "random_pair"}:
            raise ValueError(f"Unsupported feature_type={feature_type}.")

        self.n_in = n_in
        self.n_targets = n_targets
        self.n_quantiles = len(self.quantiles)
        self.feature_type = feature_type
        self.latent_dim = latent_dim
        self.n_features = n_features

        self.lower_output_layer = nn.Linear(n_in, n_targets * 3)
        self.dropout = nn.Dropout(p=dropout)

        if self.feature_type == "classical":
            self.projection = None
            self.feature_layer = None
            upper_input_size = n_in
        elif self.feature_type == "quantum_frozen":
            self.projection = nn.Linear(n_in, latent_dim)
            self.feature_layer = VariationalQuantumLayer(latent_dim=latent_dim,
                                                         n_qubits=n_qubits,
                                                         n_layers=n_quantum_layers,
                                                         backend=backend,
                                                         shots=shots)
            for parameter in self.feature_layer.parameters():
                parameter.requires_grad = False
            upper_input_size = n_in + n_qubits
        else:
            self.projection = nn.Linear(n_in, latent_dim)
            self.feature_layer = FixedPairwiseRandomFeatureLayer(latent_dim=latent_dim,
                                                                 n_features=n_features,
                                                                 seed=random_seed)
            upper_input_size = n_in + n_features

        self.upper_output_layer = nn.Linear(upper_input_size, n_targets * 2)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError(f"Expected input shape [batch, sequence, hidden_size], got {tuple(x.shape)}.")
        if x.shape[-1] != self.n_in:
            raise ValueError(f"Expected hidden_size={self.n_in}, got last dimension {x.shape[-1]}.")

        lower_raw = self.lower_output_layer(self.dropout(x)).reshape(x.shape[0], x.shape[1], self.n_targets, 3)
        q05 = lower_raw[..., 0]
        q10 = q05 + F.softplus(lower_raw[..., 1])
        q50 = q10 + F.softplus(lower_raw[..., 2])

        output: Dict[str, torch.Tensor] = {}
        if self.feature_type == "classical":
            upper_input = x
        else:
            latent = self.projection(x)
            features = self.feature_layer(latent)
            upper_input = torch.cat([x, features], dim=-1)
            if self.feature_type == "quantum_frozen":
                output["quantum_features"] = features
            else:
                output["random_features"] = features

        upper_raw = self.upper_output_layer(self.dropout(upper_input)).reshape(x.shape[0], x.shape[1], self.n_targets, 2)
        q90 = q50 + F.softplus(upper_raw[..., 0])
        q95 = q90 + F.softplus(upper_raw[..., 1])

        y_hat = torch.stack([q05, q10, q50, q90, q95], dim=-1)
        output["y_hat"] = y_hat.reshape(x.shape[0], x.shape[1], self.n_targets * self.n_quantiles)
        return output
