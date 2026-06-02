from typing import Dict, Sequence

import torch
import torch.nn as nn

from neuralhydrology.modelzoo.quantile_utils import monotonic_quantile_transform


class FixedRandomFeatureLayer(nn.Module):
    """Frozen diagonal trigonometric random feature layer."""

    def __init__(self, latent_dim: int = 4, n_features: int = 4, seed: int = 0):
        super(FixedRandomFeatureLayer, self).__init__()

        if latent_dim != n_features:
            raise ValueError(f"latent_dim must equal n_features, got latent_dim={latent_dim} and n_features={n_features}.")

        self.latent_dim = latent_dim
        self.n_features = n_features
        self.seed = seed

        generator = torch.Generator()
        generator.manual_seed(seed)

        amplitude = torch.empty(n_features).uniform_(0.5, 1.5, generator=generator)
        frequency = torch.empty(n_features).uniform_(0.5, 2.0, generator=generator)
        phase = torch.empty(n_features).uniform_(-torch.pi, torch.pi, generator=generator)

        self.amplitude = nn.Parameter(amplitude, requires_grad=False)
        self.frequency = nn.Parameter(frequency, requires_grad=False)
        self.phase = nn.Parameter(phase, requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected input shape [batch, sequence, latent_dim], got {tuple(x.shape)}.")
        if x.shape[-1] != self.latent_dim:
            raise ValueError(f"Expected latent_dim={self.latent_dim}, got last dimension {x.shape[-1]}.")

        bounded = torch.tanh(x) * torch.pi
        return self.amplitude * torch.sin(self.frequency * bounded + self.phase)


class FixedPairwiseRandomFeatureLayer(nn.Module):
    """Frozen cyclic pairwise trigonometric random feature layer."""

    def __init__(self, latent_dim: int = 4, n_features: int = 4, seed: int = 0):
        super(FixedPairwiseRandomFeatureLayer, self).__init__()

        if latent_dim != n_features:
            raise ValueError(f"latent_dim must equal n_features, got latent_dim={latent_dim} and n_features={n_features}.")

        self.latent_dim = latent_dim
        self.n_features = n_features
        self.seed = seed

        generator = torch.Generator()
        generator.manual_seed(seed)

        self_weight = torch.empty(n_features).uniform_(0.5, 2.0, generator=generator)
        neighbor_weight = torch.empty(n_features).uniform_(0.5, 2.0, generator=generator)
        phase = torch.empty(n_features).uniform_(-torch.pi, torch.pi, generator=generator)

        self.self_weight = nn.Parameter(self_weight, requires_grad=False)
        self.neighbor_weight = nn.Parameter(neighbor_weight, requires_grad=False)
        self.phase = nn.Parameter(phase, requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected input shape [batch, sequence, latent_dim], got {tuple(x.shape)}.")
        if x.shape[-1] != self.latent_dim:
            raise ValueError(f"Expected latent_dim={self.latent_dim}, got last dimension {x.shape[-1]}.")

        bounded = torch.tanh(x) * torch.pi
        neighbor = torch.roll(bounded, shifts=-1, dims=-1)
        return torch.sin(self.self_weight * bounded + self.neighbor_weight * neighbor + self.phase)


class RandomFeatureQuantileHead(nn.Module):
    """Quantile head that augments hidden states with fixed random nonlinear features."""

    def __init__(self,
                 n_in: int,
                 n_targets: int,
                 quantiles: Sequence[float],
                 latent_dim: int = 4,
                 n_features: int = 4,
                 random_seed: int = 0,
                 dropout: float = 0.0,
                 monotonic_quantiles: bool = False):
        super(RandomFeatureQuantileHead, self).__init__()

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
        self.random_feature_layer = FixedRandomFeatureLayer(latent_dim=latent_dim,
                                                            n_features=n_features,
                                                            seed=random_seed)
        self.dropout = nn.Dropout(p=dropout)
        self.output_layer = nn.Linear(n_in + n_features, n_targets * self.n_quantiles)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError(f"Expected input shape [batch, sequence, hidden_size], got {tuple(x.shape)}.")
        if x.shape[-1] != self.n_in:
            raise ValueError(f"Expected hidden_size={self.n_in}, got last dimension {x.shape[-1]}.")

        latent = self.projection(x)
        random_features = self.random_feature_layer(latent)
        combined = torch.cat([x, random_features], dim=-1)
        y_hat = self.output_layer(self.dropout(combined))
        if self.monotonic_quantiles:
            y_hat = monotonic_quantile_transform(y_hat, n_targets=self.n_targets, n_quantiles=self.n_quantiles)

        return {"y_hat": y_hat, "random_features": random_features}


class PairwiseRandomFeatureQuantileHead(nn.Module):
    """Quantile head that augments hidden states with fixed pairwise random nonlinear features."""

    def __init__(self,
                 n_in: int,
                 n_targets: int,
                 quantiles: Sequence[float],
                 latent_dim: int = 4,
                 n_features: int = 4,
                 random_seed: int = 0,
                 dropout: float = 0.0,
                 monotonic_quantiles: bool = False):
        super(PairwiseRandomFeatureQuantileHead, self).__init__()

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
        self.random_feature_layer = FixedPairwiseRandomFeatureLayer(latent_dim=latent_dim,
                                                                    n_features=n_features,
                                                                    seed=random_seed)
        self.dropout = nn.Dropout(p=dropout)
        self.output_layer = nn.Linear(n_in + n_features, n_targets * self.n_quantiles)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError(f"Expected input shape [batch, sequence, hidden_size], got {tuple(x.shape)}.")
        if x.shape[-1] != self.n_in:
            raise ValueError(f"Expected hidden_size={self.n_in}, got last dimension {x.shape[-1]}.")

        latent = self.projection(x)
        random_features = self.random_feature_layer(latent)
        combined = torch.cat([x, random_features], dim=-1)
        y_hat = self.output_layer(self.dropout(combined))
        if self.monotonic_quantiles:
            y_hat = monotonic_quantile_transform(y_hat, n_targets=self.n_targets, n_quantiles=self.n_quantiles)

        return {"y_hat": y_hat, "random_features": random_features}
