import argparse
import math
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from neuralhydrology.datautils.utils import load_scaler
from neuralhydrology.datasetzoo import get_dataset
from neuralhydrology.modelzoo import get_model
from neuralhydrology.utils.config import Config


def _latest_checkpoint(run_dir: Path) -> Path:
    checkpoints = sorted(run_dir.glob("model_epoch*.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"No model_epoch*.pt checkpoint found in {run_dir}")
    return checkpoints[-1]


def _move_to_device(data: Any, device: torch.device) -> Any:
    if isinstance(data, torch.Tensor):
        return data.to(device)
    if isinstance(data, dict):
        return {key: _move_to_device(value, device) for key, value in data.items()}
    return data


def _pinball_by_quantile(y_hat: torch.Tensor, y: torch.Tensor, quantiles: torch.Tensor,
                         predict_last_n: int) -> tuple[list[float], int, int]:
    y_hat = y_hat[:, -predict_last_n:, :, :]
    y = y[:, -predict_last_n:, :]
    mask = ~torch.isnan(y)
    error = y.unsqueeze(-1).expand_as(y_hat) - y_hat
    loss = torch.maximum(quantiles.view(1, 1, 1, -1) * error, (quantiles.view(1, 1, 1, -1) - 1.0) * error)
    expanded_mask = mask.unsqueeze(-1).expand_as(loss)

    losses = []
    for idx in range(len(quantiles)):
        quantile_loss = loss[..., idx][expanded_mask[..., idx]]
        losses.append(float(quantile_loss.mean().detach().cpu()))

    return losses, int(mask.sum().item()), int((~mask).sum().item())


def _crossing_rate(y_hat: torch.Tensor) -> tuple[float, int, int]:
    violations = y_hat[..., :-1] > y_hat[..., 1:]
    violation_count = int(violations.sum().item())
    comparison_count = violations.numel()
    rate = violation_count / comparison_count if comparison_count else math.nan
    return rate, violation_count, comparison_count


def _report(run_dir: Path, period: str, batch_size: int) -> None:
    cfg = Config(run_dir / "config.yml")
    device = torch.device(cfg.device if cfg.device is not None else "cpu")
    checkpoint_path = _latest_checkpoint(run_dir)

    model = get_model(cfg).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.eval()

    scaler = load_scaler(run_dir)
    dataset = get_dataset(cfg=cfg, is_train=False, period=period, scaler=scaler)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=dataset.collate_fn)
    batch = next(iter(loader))
    batch_on_device = _move_to_device(batch, device)

    with torch.no_grad():
        prediction = model(batch_on_device)

    y_hat = prediction["y_hat"].detach().cpu()
    y = batch["y"].detach().cpu()
    n_targets = len(cfg.target_variables)
    n_quantiles = len(cfg.quantiles)
    expected_last_dim = n_targets * n_quantiles

    if y_hat.ndim != 3:
        raise RuntimeError(f"Expected y_hat with 3 dimensions [batch, sequence, outputs], got {tuple(y_hat.shape)}")
    if y_hat.shape[-1] != expected_last_dim:
        raise RuntimeError(f"Expected y_hat last dimension {expected_last_dim}, got {y_hat.shape[-1]}")

    y_hat_quantiles = y_hat.reshape(y_hat.shape[0], y_hat.shape[1], n_targets, n_quantiles)
    quantiles = torch.tensor(cfg.quantiles, dtype=y_hat_quantiles.dtype)
    crossing_rate, crossing_count, crossing_total = _crossing_rate(y_hat_quantiles)
    pinball_losses, observed_count, nan_count = _pinball_by_quantile(y_hat_quantiles, y, quantiles, cfg.predict_last_n)

    print(f"run directory: {run_dir}")
    print(f"checkpoint: {checkpoint_path.name}")
    print(f"period: {period}")
    print(f"model name: {cfg.model}")
    print(f"selected device: {device}")
    print(f"target variables: {cfg.target_variables}")
    print(f"quantile names: {[f'q{q:g}' for q in cfg.quantiles]}")
    print(f"monotonic_quantiles: {cfg.monotonic_quantiles}")
    print(f"raw y_hat shape: {tuple(y_hat.shape)}")
    print(f"reshaped y_hat shape: {tuple(y_hat_quantiles.shape)}")
    print(f"observed y shape: {tuple(y.shape)}")
    print(f"predict_last_n used for pinball: {cfg.predict_last_n}")
    print(f"observed finite count in loss window: {observed_count}")
    print(f"observed NaN count in loss window: {nan_count}")
    print(f"quantile crossing violations: {crossing_count}/{crossing_total}")
    print(f"quantile crossing violation rate: {crossing_rate:.6f}")
    for quantile, loss in zip(cfg.quantiles, pinball_losses):
        print(f"batch pinball loss q{quantile:g}: {loss:.6f}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--period", choices=["train", "validation", "test"], default="validation")
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    for run_dir in args.run_dirs:
        _report(run_dir=run_dir, period=args.period, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
