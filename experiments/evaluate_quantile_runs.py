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


def _get_quantile_index(quantiles: list[float], quantile: float) -> int:
    for idx, value in enumerate(quantiles):
        if math.isclose(value, quantile, rel_tol=0.0, abs_tol=1e-8):
            return idx
    raise ValueError(f"Required quantile {quantile} missing from {quantiles}")


def _pinball_losses(y_hat: torch.Tensor, y: torch.Tensor, quantiles: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    error = y.unsqueeze(-1).expand_as(y_hat) - y_hat
    quantiles = quantiles.view(1, 1, 1, -1)
    loss = torch.maximum(quantiles * error, (quantiles - 1.0) * error)
    expanded_mask = mask.unsqueeze(-1).expand_as(loss)

    losses = []
    for idx in range(quantiles.shape[-1]):
        losses.append(loss[..., idx][expanded_mask[..., idx]].mean())
    return torch.stack(losses)


def _coverage(y_hat: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, lower_idx: int, upper_idx: int) -> torch.Tensor:
    lower = y_hat[..., lower_idx]
    upper = y_hat[..., upper_idx]
    covered = (y >= lower) & (y <= upper) & mask
    return covered.sum() / mask.sum()


def _interval_width(y_hat: torch.Tensor, mask: torch.Tensor, lower_idx: int, upper_idx: int) -> torch.Tensor:
    width = y_hat[..., upper_idx] - y_hat[..., lower_idx]
    return width[mask].mean()


def _crossing_rate(y_hat: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[float, int, int]:
    violations = y_hat[..., :-1] > y_hat[..., 1:]
    valid = torch.isfinite(y_hat[..., :-1]) & torch.isfinite(y_hat[..., 1:])
    if mask is not None:
        valid = valid & mask.unsqueeze(-1)
    violation_count = int(violations[valid].sum().item())
    comparison_count = int(valid.sum().item())
    rate = violation_count / comparison_count if comparison_count else math.nan
    return rate, violation_count, comparison_count


def _format_float(value: float) -> str:
    return "nan" if math.isnan(value) else f"{value:.6f}"


def _compute_metrics(y_hat: torch.Tensor,
                     y: torch.Tensor,
                     quantiles: list[float],
                     space: str,
                     target_units: list[str] | None = None) -> dict[str, Any]:
    observation_mask = torch.isfinite(y)
    prediction_mask = torch.isfinite(y_hat)
    mask = observation_mask & prediction_mask.all(dim=-1)
    quantile_tensor = torch.tensor(quantiles, dtype=y_hat.dtype)

    q05_idx = _get_quantile_index(quantiles, 0.05)
    q10_idx = _get_quantile_index(quantiles, 0.1)
    q50_idx = _get_quantile_index(quantiles, 0.5)
    q90_idx = _get_quantile_index(quantiles, 0.9)
    q95_idx = _get_quantile_index(quantiles, 0.95)

    pinball_by_quantile = _pinball_losses(y_hat, y, quantile_tensor, mask)
    q50_mae = torch.abs(y_hat[..., q50_idx] - y)[mask].mean()
    crossing_rate, crossing_count, crossing_total = _crossing_rate(y_hat, mask)

    finite_y = y[mask]
    high_flow_threshold = torch.quantile(finite_y, 0.9)
    high_flow_mask = mask & (y >= high_flow_threshold)
    if high_flow_mask.any():
        high_pinball = _pinball_losses(y_hat, y, quantile_tensor, high_flow_mask).mean()
        high_q05_q95_coverage = _coverage(y_hat, y, high_flow_mask, q05_idx, q95_idx)
        high_q50_mae = torch.abs(y_hat[..., q50_idx] - y)[high_flow_mask].mean()
    else:
        high_pinball = torch.tensor(float("nan"))
        high_q05_q95_coverage = torch.tensor(float("nan"))
        high_q50_mae = torch.tensor(float("nan"))

    return {
        "space": space,
        "target_units": target_units,
        "finite_observation_count": int(observation_mask.sum().item()),
        "finite_prediction_count": int(prediction_mask.sum().item()),
        "finite_pair_count": int(mask.sum().item()),
        "pinball_by_quantile": [float(value.item()) for value in pinball_by_quantile],
        "mean_pinball_loss": float(pinball_by_quantile.mean().item()),
        "q05_q95_coverage": float(_coverage(y_hat, y, mask, q05_idx, q95_idx).item()),
        "q10_q90_coverage": float(_coverage(y_hat, y, mask, q10_idx, q90_idx).item()),
        "q05_q95_width": float(_interval_width(y_hat, mask, q05_idx, q95_idx).item()),
        "q10_q90_width": float(_interval_width(y_hat, mask, q10_idx, q90_idx).item()),
        "q50_mae": float(q50_mae.item()),
        "crossing_rate": crossing_rate,
        "crossing_count": crossing_count,
        "crossing_total": crossing_total,
        "high_flow_threshold_p90": float(high_flow_threshold.item()),
        "high_flow_count": int(high_flow_mask.sum().item()),
        "high_q05_q95_coverage": float(high_q05_q95_coverage.item()),
        "high_q50_mae": float(high_q50_mae.item()),
        "high_mean_pinball_loss": float(high_pinball.item()),
    }


def _inverse_transform_targets(y_hat: torch.Tensor,
                               y: torch.Tensor,
                               scaler: dict[str, Any],
                               target_variables: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    if "xarray_feature_scale" not in scaler or "xarray_feature_center" not in scaler:
        raise RuntimeError("Scaler does not contain xarray_feature_scale and xarray_feature_center.")

    feature_scale = scaler["xarray_feature_scale"][target_variables].to_array().values
    feature_center = scaler["xarray_feature_center"][target_variables].to_array().values
    scale = torch.as_tensor(feature_scale, dtype=y_hat.dtype).view(1, 1, len(target_variables), 1)
    center = torch.as_tensor(feature_center, dtype=y_hat.dtype).view(1, 1, len(target_variables), 1)

    y_hat_inverse = y_hat * scale + center
    y_inverse = y * scale.squeeze(-1) + center.squeeze(-1)
    return y_hat_inverse, y_inverse


def _evaluate_run(run_dir: Path, period: str, batch_size: int, inverse_transform: bool) -> dict[str, Any]:
    cfg = Config(run_dir / "config.yml")
    checkpoint = _latest_checkpoint(run_dir)
    device = torch.device(cfg.device if cfg.device is not None else "cpu")

    model = get_model(cfg).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()

    scaler = load_scaler(run_dir)
    dataset = get_dataset(cfg=cfg, is_train=False, period=period, scaler=scaler)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=dataset.collate_fn)

    y_hat_batches = []
    y_batches = []
    n_targets = len(cfg.target_variables)
    n_quantiles = len(cfg.quantiles)
    expected_last_dim = n_targets * n_quantiles
    predict_last_n = cfg.predict_last_n
    if not isinstance(predict_last_n, int):
        if len(predict_last_n) != 1:
            raise ValueError("This diagnostic currently supports a single validation frequency.")
        predict_last_n = list(predict_last_n.values())[0]

    with torch.no_grad():
        for batch in loader:
            batch_on_device = _move_to_device(batch, device)
            prediction = model(batch_on_device)
            y_hat = prediction["y_hat"].detach().cpu()
            y = batch["y"].detach().cpu()

            if y_hat.ndim != 3:
                raise RuntimeError(f"Expected y_hat [batch, sequence, outputs], got {tuple(y_hat.shape)}")
            if y_hat.shape[-1] != expected_last_dim:
                raise RuntimeError(f"Expected y_hat last dimension {expected_last_dim}, got {y_hat.shape[-1]}")

            y_hat = y_hat[:, -predict_last_n:, :].reshape(y_hat.shape[0], predict_last_n, n_targets, n_quantiles)
            y = y[:, -predict_last_n:, :]
            y_hat_batches.append(y_hat)
            y_batches.append(y)

    y_hat_all = torch.cat(y_hat_batches, dim=0)
    y_all = torch.cat(y_batches, dim=0)

    metric_sets = [
        _compute_metrics(y_hat=y_hat_all, y=y_all, quantiles=cfg.quantiles, space="normalized")
    ]
    if inverse_transform:
        y_hat_inverse, y_inverse = _inverse_transform_targets(y_hat=y_hat_all,
                                                              y=y_all,
                                                              scaler=scaler,
                                                              target_variables=cfg.target_variables)
        metric_sets.append(_compute_metrics(y_hat=y_hat_inverse,
                                            y=y_inverse,
                                            quantiles=cfg.quantiles,
                                            space="physical",
                                            target_units=cfg.target_variables))

    return {
        "run_dir": str(run_dir),
        "checkpoint": checkpoint.name,
        "model": cfg.model,
        "period": period,
        "device": str(device),
        "target_variables": cfg.target_variables,
        "quantiles": cfg.quantiles,
        "quantile_names": [f"q{q:g}" for q in cfg.quantiles],
        "monotonic_quantiles": cfg.monotonic_quantiles,
        "samples": y_hat_all.shape[0],
        "predict_last_n": predict_last_n,
        "y_hat_shape": tuple(y_hat_all.shape),
        "y_shape": tuple(y_all.shape),
        "metric_sets": metric_sets,
    }


def _print_run_details(result: dict[str, Any]) -> None:
    print(f"run directory: {result['run_dir']}")
    print(f"checkpoint: {result['checkpoint']}")
    print(f"model: {result['model']}")
    print(f"period: {result['period']}")
    print(f"device: {result['device']}")
    print(f"target variables: {result['target_variables']}")
    print(f"quantile names: {result['quantile_names']}")
    print(f"monotonic_quantiles: {result['monotonic_quantiles']}")
    print(f"evaluated samples: {result['samples']}")
    print(f"predict_last_n: {result['predict_last_n']}")
    print(f"preserved y_hat shape [sample, time, target, quantile]: {result['y_hat_shape']}")
    print(f"observed y shape [sample, time, target]: {result['y_shape']}")
    for metrics in result["metric_sets"]:
        print(f"metric space: {metrics['space']}")
        if metrics["target_units"] is not None:
            print(f"target units after inverse transform: {metrics['target_units']}")
        print(f"finite observation count: {metrics['finite_observation_count']}")
        print(f"finite prediction count: {metrics['finite_prediction_count']}")
        print(f"finite paired count used for metrics: {metrics['finite_pair_count']}")
        for quantile_name, loss in zip(result["quantile_names"], metrics["pinball_by_quantile"]):
            print(f"pinball loss {quantile_name}: {_format_float(loss)}")
    print()


def _print_comparison_table(results: list[dict[str, Any]]) -> None:
    columns = [
        ("model", "model"),
        ("space", "space"),
        ("mean_pinball", "mean_pinball_loss"),
        ("q05_q95_cov", "q05_q95_coverage"),
        ("q10_q90_cov", "q10_q90_coverage"),
        ("q05_q95_width", "q05_q95_width"),
        ("q10_q90_width", "q10_q90_width"),
        ("q50_mae", "q50_mae"),
        ("crossing_rate", "crossing_rate"),
        ("finite_obs", "finite_observation_count"),
        ("finite_pred", "finite_prediction_count"),
        ("finite_pairs", "finite_pair_count"),
        ("high_count", "high_flow_count"),
        ("high_q05_q95_cov", "high_q05_q95_coverage"),
        ("high_q50_mae", "high_q50_mae"),
        ("high_mean_pinball", "high_mean_pinball_loss"),
    ]

    header = " | ".join(name for name, _ in columns)
    print(header)
    print(" | ".join("-" * len(name) for name, _ in columns))
    for result in results:
        for metrics in result["metric_sets"]:
            row = {"model": result["model"], **metrics}
            values = []
            for _, key in columns:
                value = row[key]
                if isinstance(value, float):
                    values.append(_format_float(value))
                else:
                    values.append(str(value))
            print(" | ".join(values))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--period", choices=["train", "validation", "test"], default="validation")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--inverse-transform", action="store_true")
    args = parser.parse_args()

    results = [_evaluate_run(run_dir=run_dir,
                             period=args.period,
                             batch_size=args.batch_size,
                             inverse_transform=args.inverse_transform)
               for run_dir in args.run_dirs]
    for result in results:
        _print_run_details(result)
    _print_comparison_table(results)
    print()
    print("Note: normalized metrics use model-output space. Physical metrics, when requested, use the saved")
    print("train_data scaler with the same target rescaling convention as NeuralHydrology's tester.")
    print("No core tester/export path is used.")


if __name__ == "__main__":
    main()
