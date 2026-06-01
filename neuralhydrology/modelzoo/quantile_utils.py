import torch
import torch.nn.functional as F


def monotonic_quantile_transform(y_hat: torch.Tensor, n_targets: int, n_quantiles: int) -> torch.Tensor:
    """Convert raw quantile outputs into monotonic quantiles without adding parameters."""
    if n_quantiles <= 1:
        return y_hat

    original_shape = y_hat.shape
    y_hat = y_hat.reshape(*original_shape[:-1], n_targets, n_quantiles)

    lowest_quantile = y_hat[..., :1]
    increments = F.softplus(y_hat[..., 1:])
    monotonic_quantiles = torch.cat([lowest_quantile, lowest_quantile + torch.cumsum(increments, dim=-1)], dim=-1)

    return monotonic_quantiles.reshape(original_shape)
