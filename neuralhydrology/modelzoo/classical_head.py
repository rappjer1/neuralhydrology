from typing import Dict, Sequence

import torch
import torch.nn as nn

from neuralhydrology.modelzoo.quantile_utils import monotonic_quantile_transform


class ClassicalProjectionLayer(nn.Module):
    """Small trainable classical feature layer with the same parameter shape as the quantum variational weights."""

    def __init__(self, latent_dim: int = 4, n_features: int = 4, n_layers: int = 2):
        super(ClassicalProjectionLayer, self).__init__()

        if latent_dim != n_features:
            raise ValueError(f"latent_dim must equal n_features, got latent_dim={latent_dim} and n_features={n_features}.")

        self.latent_dim = latent_dim
        self.n_features = n_features
        self.n_layers = n_layers
        self.weights = nn.Parameter(0.01 * torch.randn(n_layers, n_features, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected input shape [batch, sequence, latent_dim], got {tuple(x.shape)}.")
        if x.shape[-1] != self.latent_dim:
            raise ValueError(f"Expected latent_dim={self.latent_dim}, got last dimension {x.shape[-1]}.")

        features = torch.tanh(x)
        for layer_weights in self.weights:
            scale = layer_weights[:, 0]
            shift = layer_weights[:, 1]
            mix = layer_weights[:, 2]
            rolled = torch.roll(features, shifts=1, dims=-1)
            features = torch.tanh(features * scale + rolled * mix + shift)

        return features


class ClassicalQuantileHead(nn.Module):
    """Quantile head that augments hidden states with small classical projection features."""

    def __init__(self,
                 n_in: int,
                 n_targets: int,
                 quantiles: Sequence[float],
                 latent_dim: int = 4,
                 n_features: int = 4,
                 n_layers: int = 2,
                 dropout: float = 0.0,
                 monotonic_quantiles: bool = False):
        super(ClassicalQuantileHead, self).__init__()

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
        self.n_features = n_features
        self.monotonic_quantiles = monotonic_quantiles

        self.projection = nn.Linear(n_in, latent_dim)
        self.classical_layer = ClassicalProjectionLayer(latent_dim=latent_dim, n_features=n_features, n_layers=n_layers)
        self.dropout = nn.Dropout(p=dropout)
        self.output_layer = nn.Linear(n_in + n_features, n_targets * self.n_quantiles)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Perform a forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Hidden states of shape [batch, sequence, hidden_size].

        Returns
        -------
        Dict[str, torch.Tensor]
            Predictions under 'y_hat' and classical control features under 'classical_features'.
        """
        if x.ndim != 3:
            raise ValueError(f"Expected input shape [batch, sequence, hidden_size], got {tuple(x.shape)}.")
        if x.shape[-1] != self.n_in:
            raise ValueError(f"Expected hidden_size={self.n_in}, got last dimension {x.shape[-1]}.")

        latent = self.projection(x)
        classical_features = self.classical_layer(latent)
        combined = torch.cat([x, classical_features], dim=-1)
        y_hat = self.output_layer(self.dropout(combined))
        if self.monotonic_quantiles:
            y_hat = monotonic_quantile_transform(y_hat, n_targets=self.n_targets, n_quantiles=self.n_quantiles)

        return {"y_hat": y_hat, "classical_features": classical_features}
