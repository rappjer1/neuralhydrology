import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from evaluate_quantile_runs import _inverse_transform_targets, _latest_checkpoint, _move_to_device
from neuralhydrology.datautils.utils import load_scaler
from neuralhydrology.datasetzoo import get_dataset
from neuralhydrology.modelzoo import get_model
from neuralhydrology.utils.config import Config


SUMMARY_COLUMNS = [
    "seed",
    "run_dir",
    "checkpoint",
    "feature",
    "mean",
    "std",
    "min",
    "max",
    "frac_abs_gt_0_95",
    "frac_abs_gt_0_99",
    "high_flow_mean",
    "high_flow_std",
    "non_high_flow_mean",
    "non_high_flow_std",
    "high_minus_non_high",
    "n_samples_valid",
    "high_flow_count",
    "mean_abs_q50_error",
    "mean_interval_width",
    "observed_p90",
]

CORRELATION_COLUMNS = [
    "seed",
    "run_dir",
    "checkpoint",
    "feature",
    "corr_q50_error",
    "corr_abs_q50_error",
    "corr_interval_width",
    "corr_observed_flow_percentile",
    "n_corr_samples",
]

BASIN_COLUMNS = [
    "seed",
    "run_dir",
    "basin",
    "n_samples",
    "q50_mae",
    "mean_interval_width",
    "mean_observed_flow",
    "high_flow_fraction",
]


def _predict_last_n(cfg: Config) -> int:
    predict_last_n = cfg.predict_last_n
    if isinstance(predict_last_n, int):
        return predict_last_n
    if len(predict_last_n) != 1:
        raise ValueError("This diagnostic currently supports a single validation frequency.")
    return list(predict_last_n.values())[0]


def _get_quantile_index(quantiles: list[float], quantile: float) -> int:
    for idx, value in enumerate(quantiles):
        if math.isclose(value, quantile, rel_tol=0.0, abs_tol=1e-8):
            return idx
    raise ValueError(f"Required quantile {quantile} missing from {quantiles}")


def _pearson(x: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    mask = np.isfinite(x) & np.isfinite(y)
    count = int(mask.sum())
    if count < 2:
        return math.nan, count

    x_valid = x[mask]
    y_valid = y[mask]
    if np.std(x_valid) == 0.0 or np.std(y_valid) == 0.0:
        return math.nan, count
    return float(np.corrcoef(x_valid, y_valid)[0, 1]), count


def _percentile_ranks(values: np.ndarray) -> np.ndarray:
    ranks = np.full(values.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(values)
    valid_values = values[valid]
    if valid_values.size == 0:
        return ranks
    order = np.argsort(valid_values, kind="mergesort")
    sorted_ranks = np.empty_like(order, dtype=np.float64)
    if valid_values.size == 1:
        sorted_ranks[order] = 1.0
    else:
        sorted_ranks[order] = np.arange(valid_values.size, dtype=np.float64) / (valid_values.size - 1)
    ranks[valid] = sorted_ranks
    return ranks


def _safe_stat(values: np.ndarray, fn) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return math.nan
    return float(fn(finite))


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _collect_run(run_dir: Path, period: str, batch_size: int) -> dict[str, Any]:
    cfg = Config(run_dir / "config.yml")
    if cfg.model != "quantumlstm":
        raise ValueError(f"Expected model quantumlstm, got {cfg.model}.")
    if len(cfg.target_variables) != 1:
        raise ValueError("This diagnostic currently expects a single target variable.")

    checkpoint = _latest_checkpoint(run_dir)
    device = torch.device(cfg.device if cfg.device is not None else "cpu")
    model = get_model(cfg).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()

    scaler = load_scaler(run_dir)
    dataset = get_dataset(cfg=cfg, is_train=False, period=period, scaler=scaler)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=dataset.collate_fn)

    predict_last_n = _predict_last_n(cfg)
    n_targets = len(cfg.target_variables)
    n_quantiles = len(cfg.quantiles)
    expected_last_dim = n_targets * n_quantiles

    feature_batches = []
    prediction_batches = []
    observation_batches = []
    basin_ids = []
    sample_offset = 0

    with torch.no_grad():
        for batch in loader:
            current_batch_size = batch["y"].shape[0]
            batch_basin_ids = [dataset.lookup_table[idx][0]
                               for idx in range(sample_offset, sample_offset + current_batch_size)]
            sample_offset += current_batch_size

            batch_on_device = _move_to_device(batch, device)
            prediction = model(batch_on_device)
            y_hat = prediction["y_hat"].detach().cpu()
            quantum_features = prediction["quantum_features"].detach().cpu()
            y = batch["y"].detach().cpu()

            if y_hat.ndim != 3:
                raise RuntimeError(f"Expected y_hat [batch, sequence, outputs], got {tuple(y_hat.shape)}")
            if y_hat.shape[-1] != expected_last_dim:
                raise RuntimeError(f"Expected y_hat last dimension {expected_last_dim}, got {y_hat.shape[-1]}")
            if quantum_features.ndim != 3:
                raise RuntimeError("Expected quantum_features [batch, sequence, n_qubits].")

            y_hat = y_hat[:, -predict_last_n:, :].reshape(y_hat.shape[0], predict_last_n, n_targets, n_quantiles)
            y = y[:, -predict_last_n:, :]
            quantum_features = quantum_features[:, -predict_last_n:, :]

            y_hat_inverse, y_inverse = _inverse_transform_targets(y_hat=y_hat,
                                                                  y=y,
                                                                  scaler=scaler,
                                                                  target_variables=cfg.target_variables)
            feature_batches.append(quantum_features)
            prediction_batches.append(y_hat_inverse)
            observation_batches.append(y_inverse)
            basin_ids.extend(np.repeat(np.array(batch_basin_ids, dtype=object), predict_last_n).tolist())

    quantum_features_all = torch.cat(feature_batches, dim=0).reshape(-1, feature_batches[0].shape[-1]).numpy()
    y_hat_all = torch.cat(prediction_batches, dim=0).reshape(-1, n_targets, n_quantiles).numpy()
    y_all = torch.cat(observation_batches, dim=0).reshape(-1, n_targets).numpy()

    q05_idx = _get_quantile_index(cfg.quantiles, 0.05)
    q50_idx = _get_quantile_index(cfg.quantiles, 0.5)
    q95_idx = _get_quantile_index(cfg.quantiles, 0.95)

    observed = y_all[:, 0]
    q50 = y_hat_all[:, 0, q50_idx]
    interval_width = y_hat_all[:, 0, q95_idx] - y_hat_all[:, 0, q05_idx]
    q50_error = q50 - observed
    abs_q50_error = np.abs(q50_error)
    valid_mask = (np.isfinite(observed) & np.isfinite(q50) & np.isfinite(interval_width) &
                  np.all(np.isfinite(quantum_features_all), axis=1))

    observed_p90 = _safe_stat(observed[valid_mask], lambda values: np.percentile(values, 90))
    high_flow_mask = valid_mask & (observed >= observed_p90)
    non_high_flow_mask = valid_mask & (observed < observed_p90)
    observed_percentile = _percentile_ranks(observed)

    seed = cfg.as_dict().get("seed")
    common = {
        "seed": seed,
        "run_dir": str(run_dir),
        "checkpoint": checkpoint.name,
    }

    summary_rows = []
    correlation_rows = []
    for feature_idx in range(quantum_features_all.shape[1]):
        feature = quantum_features_all[:, feature_idx]
        valid_feature = feature[valid_mask]
        high_values = feature[high_flow_mask]
        non_high_values = feature[non_high_flow_mask]
        corr_q50_error, corr_count = _pearson(feature[valid_mask], q50_error[valid_mask])
        corr_abs_q50_error, _ = _pearson(feature[valid_mask], abs_q50_error[valid_mask])
        corr_interval_width, _ = _pearson(feature[valid_mask], interval_width[valid_mask])
        corr_observed_percentile, _ = _pearson(feature[valid_mask], observed_percentile[valid_mask])

        summary_rows.append({
            **common,
            "feature": f"qfeature_{feature_idx}",
            "mean": _safe_stat(valid_feature, np.mean),
            "std": _safe_stat(valid_feature, np.std),
            "min": _safe_stat(valid_feature, np.min),
            "max": _safe_stat(valid_feature, np.max),
            "frac_abs_gt_0_95": _safe_stat(np.abs(valid_feature) > 0.95, np.mean),
            "frac_abs_gt_0_99": _safe_stat(np.abs(valid_feature) > 0.99, np.mean),
            "high_flow_mean": _safe_stat(high_values, np.mean),
            "high_flow_std": _safe_stat(high_values, np.std),
            "non_high_flow_mean": _safe_stat(non_high_values, np.mean),
            "non_high_flow_std": _safe_stat(non_high_values, np.std),
            "high_minus_non_high": _safe_stat(high_values, np.mean) - _safe_stat(non_high_values, np.mean),
            "n_samples_valid": int(valid_mask.sum()),
            "high_flow_count": int(high_flow_mask.sum()),
            "mean_abs_q50_error": _safe_stat(abs_q50_error[valid_mask], np.mean),
            "mean_interval_width": _safe_stat(interval_width[valid_mask], np.mean),
            "observed_p90": observed_p90,
        })
        correlation_rows.append({
            **common,
            "feature": f"qfeature_{feature_idx}",
            "corr_q50_error": corr_q50_error,
            "corr_abs_q50_error": corr_abs_q50_error,
            "corr_interval_width": corr_interval_width,
            "corr_observed_flow_percentile": corr_observed_percentile,
            "n_corr_samples": corr_count,
        })

    basin_values = defaultdict(lambda: {
        "abs_error": [],
        "interval_width": [],
        "observed": [],
        "high": [],
    })
    for basin, valid, abs_error, width, obs, is_high in zip(basin_ids,
                                                           valid_mask,
                                                           abs_q50_error,
                                                           interval_width,
                                                           observed,
                                                           high_flow_mask):
        if not valid:
            continue
        basin_values[basin]["abs_error"].append(float(abs_error))
        basin_values[basin]["interval_width"].append(float(width))
        basin_values[basin]["observed"].append(float(obs))
        basin_values[basin]["high"].append(float(is_high))

    basin_rows = []
    for basin, values in basin_values.items():
        basin_rows.append({
            "seed": seed,
            "run_dir": str(run_dir),
            "basin": basin,
            "n_samples": len(values["abs_error"]),
            "q50_mae": float(np.mean(values["abs_error"])),
            "mean_interval_width": float(np.mean(values["interval_width"])),
            "mean_observed_flow": float(np.mean(values["observed"])),
            "high_flow_fraction": float(np.mean(values["high"])),
        })

    return {
        "seed": seed,
        "run_dir": str(run_dir),
        "checkpoint": checkpoint.name,
        "n_valid": int(valid_mask.sum()),
        "high_flow_count": int(high_flow_mask.sum()),
        "mean_abs_q50_error": _safe_stat(abs_q50_error[valid_mask], np.mean),
        "mean_interval_width": _safe_stat(interval_width[valid_mask], np.mean),
        "feature_std_mean": _safe_stat(np.array([row["std"] for row in summary_rows]), np.mean),
        "feature_std_min": _safe_stat(np.array([row["std"] for row in summary_rows]), np.min),
        "feature_sat_99_max": _safe_stat(np.array([row["frac_abs_gt_0_99"] for row in summary_rows]), np.max),
        "max_abs_corr_abs_q50_error": _safe_stat(
            np.abs(np.array([row["corr_abs_q50_error"] for row in correlation_rows])), np.max),
        "max_abs_corr_interval_width": _safe_stat(
            np.abs(np.array([row["corr_interval_width"] for row in correlation_rows])), np.max),
        "summary_rows": summary_rows,
        "correlation_rows": correlation_rows,
        "basin_rows": basin_rows,
    }


def _format_float(value: float) -> str:
    return "nan" if math.isnan(value) else f"{value:.6f}"


def _print_compact_summary(results: list[dict[str, Any]]) -> None:
    columns = [
        "seed",
        "mean_abs_q50_error",
        "mean_interval_width",
        "feature_std_mean",
        "feature_std_min",
        "feature_sat_99_max",
        "max_abs_corr_abs_q50_error",
        "max_abs_corr_interval_width",
        "worst_basin",
        "worst_basin_q50_mae",
    ]
    print(" | ".join(columns))
    print(" | ".join("-" * len(column) for column in columns))
    for result in results:
        worst_basin = max(result["basin_rows"], key=lambda row: row["q50_mae"])
        row = {
            **result,
            "worst_basin": worst_basin["basin"],
            "worst_basin_q50_mae": worst_basin["q50_mae"],
        }
        values = []
        for column in columns:
            value = row[column]
            values.append(_format_float(value) if isinstance(value, float) else str(value))
        print(" | ".join(values))


def _print_seed_222_check(results: list[dict[str, Any]]) -> None:
    seed_222 = next((result for result in results if result["seed"] == 222), None)
    if seed_222 is None:
        return
    other_results = [result for result in results if result["seed"] != 222]
    if not other_results:
        return

    other_std_mean = np.mean([result["feature_std_mean"] for result in other_results])
    other_sat_max = np.max([result["feature_sat_99_max"] for result in other_results])
    other_error_corr = np.max([result["max_abs_corr_abs_q50_error"] for result in other_results])

    collapse = seed_222["feature_std_mean"] < 0.5 * other_std_mean
    saturation = seed_222["feature_sat_99_max"] > max(0.5, 2.0 * other_sat_max)
    larger_error_corr = seed_222["max_abs_corr_abs_q50_error"] > max(0.2, 1.5 * other_error_corr)

    print()
    print("seed 222 diagnostic check")
    print(f"feature collapse signal: {collapse}")
    print(f"saturation signal: {saturation}")
    print(f"larger abs-error correlation signal: {larger_error_corr}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--period", choices=["train", "validation", "test"], default="validation")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--summary-csv", type=Path,
                        default=Path("experiments/results/quantum_feature_summary.csv"))
    parser.add_argument("--correlations-csv", type=Path,
                        default=Path("experiments/results/quantum_feature_correlations.csv"))
    parser.add_argument("--basin-mae-csv", type=Path,
                        default=Path("experiments/results/quantum_feature_basin_mae.csv"))
    args = parser.parse_args()

    results = [_collect_run(run_dir=run_dir, period=args.period, batch_size=args.batch_size)
               for run_dir in args.run_dirs]
    summary_rows = [row for result in results for row in result["summary_rows"]]
    correlation_rows = [row for result in results for row in result["correlation_rows"]]
    basin_rows = [row for result in results for row in result["basin_rows"]]

    _write_csv(args.summary_csv, summary_rows, SUMMARY_COLUMNS)
    _write_csv(args.correlations_csv, correlation_rows, CORRELATION_COLUMNS)
    _write_csv(args.basin_mae_csv, basin_rows, BASIN_COLUMNS)

    print(f"summary csv: {args.summary_csv}")
    print(f"correlations csv: {args.correlations_csv}")
    print(f"basin mae csv: {args.basin_mae_csv}")
    print()
    _print_compact_summary(results)
    _print_seed_222_check(results)


if __name__ == "__main__":
    main()
