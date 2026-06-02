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


TAIL_BINS = [
    ("p90_p95", 0.90, 0.95),
    ("p95_p99", 0.95, 0.99),
    ("p99_p100", 0.99, 1.00),
]
P99_TAIL_DEFINITIONS = ["global_p99_p100", "basin_p99_p100"]
COMPARISONS = [
    ("quantumlstm", "classicallstm"),
    ("quantumlstm", "quantumlstm_frozen"),
    ("quantumlstm", "randomfeaturelstm"),
    ("quantumlstm", "randompairfeaturelstm"),
    ("quantumlstm_frozen", "randompairfeaturelstm"),
    ("randomfeaturelstm", "classicallstm"),
    ("randompairfeaturelstm", "classicallstm"),
]
BOOTSTRAP_COMPARISONS = [
    ("quantumlstm", "classicallstm"),
    ("quantumlstm", "randomfeaturelstm"),
    ("quantumlstm", "randompairfeaturelstm"),
    ("quantumlstm_frozen", "randompairfeaturelstm"),
]
PAIR_METRICS = ["mean_pinball", "q50_mae", "q05_q95_cov", "q05_q95_width"]
RNG_SEED = 20260601


def _predict_last_n(cfg: Config) -> int:
    predict_last_n = cfg.predict_last_n
    if isinstance(predict_last_n, int):
        return predict_last_n
    if len(predict_last_n) != 1:
        raise ValueError("This audit currently supports a single validation frequency.")
    return list(predict_last_n.values())[0]


def _model_label(cfg: Config) -> str:
    if cfg.model.lower() == "quantumlstm" and cfg.freeze_quantum_layer:
        return "quantumlstm_frozen"
    return cfg.model.lower()


def _get_quantile_index(quantiles: list[float], quantile: float) -> int:
    for idx, value in enumerate(quantiles):
        if math.isclose(value, quantile, rel_tol=0.0, abs_tol=1e-8):
            return idx
    raise ValueError(f"Required quantile {quantile} missing from {quantiles}")


def _quantile_column_name(quantile: float) -> str:
    return f"pinball_q{str(quantile).replace('.', '')}"


def _format_float(value: float) -> str:
    return "nan" if math.isnan(value) else f"{value:.6f}"


def _safe_mean(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return math.nan
    return float(np.mean(finite))


def _safe_sum(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return math.nan
    return float(np.sum(finite))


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


def _read_run_dirs_from_csv(path: Path) -> list[Path]:
    if not path.exists():
        raise FileNotFoundError(f"Run CSV not found: {path}")

    run_dirs = []
    seen = set()
    with path.open("r", newline="", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        if "run_dir" not in reader.fieldnames:
            raise ValueError(f"CSV {path} does not contain a run_dir column.")
        for row in reader:
            run_dir = row["run_dir"]
            if run_dir and run_dir not in seen:
                run_dirs.append(Path(run_dir))
                seen.add(run_dir)
    return run_dirs


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _collect_run(run_dir: Path, period: str, batch_size: int) -> dict[str, Any]:
    cfg = Config(run_dir / "config.yml")
    if len(cfg.target_variables) != 1:
        raise ValueError("This audit currently expects one target variable.")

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

    y_hat_batches = []
    y_batches = []
    basin_ids = []
    sample_offset = 0

    with torch.no_grad():
        for batch in loader:
            current_batch_size = batch["y"].shape[0]
            batch_basin_ids = [str(dataset.lookup_table[idx][0])
                               for idx in range(sample_offset, sample_offset + current_batch_size)]
            sample_offset += current_batch_size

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
            y_hat_inverse, y_inverse = _inverse_transform_targets(y_hat=y_hat,
                                                                  y=y,
                                                                  scaler=scaler,
                                                                  target_variables=cfg.target_variables)
            y_hat_batches.append(y_hat_inverse)
            y_batches.append(y_inverse)
            basin_ids.extend(np.repeat(np.asarray(batch_basin_ids, dtype=object), predict_last_n).tolist())

    y_hat_all = torch.cat(y_hat_batches, dim=0).reshape(-1, n_quantiles).numpy()
    y_all = torch.cat(y_batches, dim=0).reshape(-1).numpy()
    basin_ids_array = np.asarray(basin_ids, dtype=object)
    sample_indices = np.arange(y_all.shape[0], dtype=np.int64)

    if basin_ids_array.shape[0] != y_all.shape[0]:
        raise RuntimeError("Basin id count does not match flattened validation sample count.")

    if device.type == "cuda":
        torch.cuda.empty_cache()

    quantiles = cfg.quantiles
    q05_idx = _get_quantile_index(quantiles, 0.05)
    q10_idx = _get_quantile_index(quantiles, 0.1)
    q50_idx = _get_quantile_index(quantiles, 0.5)
    q90_idx = _get_quantile_index(quantiles, 0.9)
    q95_idx = _get_quantile_index(quantiles, 0.95)
    quantile_array = np.asarray(quantiles, dtype=np.float64).reshape(1, -1)
    error = y_all.reshape(-1, 1) - y_hat_all
    pinball_by_quantile = np.maximum(quantile_array * error, (quantile_array - 1.0) * error)

    return {
        "run_dir": str(run_dir),
        "checkpoint": checkpoint.name,
        "model": _model_label(cfg),
        "seed": int(cfg.as_dict().get("seed")),
        "period": period,
        "target_variable": cfg.target_variables[0],
        "quantiles": quantiles,
        "quantile_names": [f"q{q:g}" for q in quantiles],
        "sample_index": sample_indices,
        "basin_id": basin_ids_array,
        "observed": y_all,
        "y_hat": y_hat_all,
        "q50_abs_error": np.abs(y_hat_all[:, q50_idx] - y_all),
        "pinball_by_quantile": pinball_by_quantile,
        "mean_pinball_sample": np.mean(pinball_by_quantile, axis=1),
        "q05_q95_width_sample": y_hat_all[:, q95_idx] - y_hat_all[:, q05_idx],
        "q10_q90_width_sample": y_hat_all[:, q90_idx] - y_hat_all[:, q10_idx],
        "q05_q95_covered_sample": ((y_all >= y_hat_all[:, q05_idx]) & (y_all <= y_hat_all[:, q95_idx])).astype(float),
        "q10_q90_covered_sample": ((y_all >= y_hat_all[:, q10_idx]) & (y_all <= y_hat_all[:, q90_idx])).astype(float),
    }


def _tail_masks(observed: np.ndarray, basin_ids: np.ndarray) -> dict[str, np.ndarray]:
    masks = {}
    global_ranks = _percentile_ranks(observed)
    for name, low, high in TAIL_BINS:
        masks[f"global_{name}"] = np.isfinite(global_ranks) & (global_ranks > low) & (global_ranks <= high)

    basin_ranks = np.full(observed.shape, np.nan, dtype=np.float64)
    for basin in np.unique(basin_ids):
        basin_mask = basin_ids == basin
        basin_ranks[basin_mask] = _percentile_ranks(observed[basin_mask])
    for name, low, high in TAIL_BINS:
        masks[f"basin_{name}"] = np.isfinite(basin_ranks) & (basin_ranks > low) & (basin_ranks <= high)
    return masks


def _sample_metrics_for_mask(run: dict[str, Any], mask: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "sample_index": run["sample_index"][mask],
        "basin_id": run["basin_id"][mask],
        "observed": run["observed"][mask],
        "mean_pinball": run["mean_pinball_sample"][mask],
        "q50_mae": run["q50_abs_error"][mask],
        "q05_q95_cov": run["q05_q95_covered_sample"][mask],
        "q10_q90_cov": run["q10_q90_covered_sample"][mask],
        "q05_q95_width": run["q05_q95_width_sample"][mask],
        "q10_q90_width": run["q10_q90_width_sample"][mask],
    }


def _group_summary(sample_metrics: dict[str, np.ndarray]) -> dict[str, Any]:
    sample_count = int(sample_metrics["observed"].shape[0])
    basin_count = int(len(set(str(value) for value in sample_metrics["basin_id"])))
    q05_q95_cov = _safe_mean(sample_metrics["q05_q95_cov"])
    q10_q90_cov = _safe_mean(sample_metrics["q10_q90_cov"])
    return {
        "sample_count": sample_count,
        "basin_count": basin_count,
        "mean_pinball": _safe_mean(sample_metrics["mean_pinball"]),
        "q50_mae": _safe_mean(sample_metrics["q50_mae"]),
        "q05_q95_cov": q05_q95_cov,
        "q10_q90_cov": q10_q90_cov,
        "q05_q95_width": _safe_mean(sample_metrics["q05_q95_width"]),
        "q10_q90_width": _safe_mean(sample_metrics["q10_q90_width"]),
        "coverage_error_90": abs(q05_q95_cov - 0.90) if math.isfinite(q05_q95_cov) else math.nan,
        "coverage_error_80": abs(q10_q90_cov - 0.80) if math.isfinite(q10_q90_cov) else math.nan,
    }


def _basin_summaries(run: dict[str, Any],
                     tail_definition: str,
                     sample_metrics: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    rows = []
    for basin in sorted(set(str(value) for value in sample_metrics["basin_id"])):
        mask = np.asarray([str(value) == basin for value in sample_metrics["basin_id"]], dtype=bool)
        basin_metrics = {key: value[mask] for key, value in sample_metrics.items()}
        summary = _group_summary(basin_metrics)
        rows.append({
            "model": run["model"],
            "seed": run["seed"],
            "tail_definition": tail_definition,
            "basin_id": basin,
            **summary,
        })
    return rows


def _metrics_by_seed_rows(run_data: list[dict[str, Any]],
                          masks_by_seed: dict[int, dict[str, np.ndarray]]) -> tuple[list[dict[str, Any]],
                                                                                     list[dict[str, Any]],
                                                                                     dict[tuple[int, str, str], dict[str, np.ndarray]]]:
    metric_rows = []
    basin_rows = []
    sample_metrics_by_key = {}

    for run in run_data:
        for tail_definition, mask in masks_by_seed[run["seed"]].items():
            sample_metrics = _sample_metrics_for_mask(run, mask)
            sample_metrics_by_key[(run["seed"], run["model"], tail_definition)] = sample_metrics
            summary = _group_summary(sample_metrics)
            metric_rows.append({
                "model": run["model"],
                "seed": run["seed"],
                "tail_definition": tail_definition,
                "tail_scope": tail_definition.split("_", 1)[0],
                "tail_bin": tail_definition.split("_", 1)[1],
                **summary,
            })
            basin_rows.extend(_basin_summaries(run, tail_definition, sample_metrics))

    return metric_rows, basin_rows, sample_metrics_by_key


def _basin_metrics_index(basin_rows: list[dict[str, Any]]) -> dict[tuple[int, str, str, str], dict[str, Any]]:
    return {
        (int(row["seed"]), row["model"], row["tail_definition"], row["basin_id"]): row
        for row in basin_rows
    }


def _paired_sample_rows(sample_metrics_by_key: dict[tuple[int, str, str], dict[str, np.ndarray]]) -> list[dict[str, Any]]:
    rows = []
    seeds = sorted({key[0] for key in sample_metrics_by_key})
    for seed in seeds:
        for tail_definition in P99_TAIL_DEFINITIONS:
            for left_model, right_model in COMPARISONS:
                left = sample_metrics_by_key[(seed, left_model, tail_definition)]
                right = sample_metrics_by_key[(seed, right_model, tail_definition)]
                if not np.array_equal(left["sample_index"], right["sample_index"]):
                    raise RuntimeError(f"Sample index mismatch for seed={seed}, {left_model} vs {right_model}.")

                diff_pinball = left["mean_pinball"] - right["mean_pinball"]
                diff_q50 = left["q50_mae"] - right["q50_mae"]
                diff_cov = left["q05_q95_cov"] - right["q05_q95_cov"]
                diff_width = left["q05_q95_width"] - right["q05_q95_width"]
                rows.append({
                    "level": "sample",
                    "seed": seed,
                    "tail_definition": tail_definition,
                    "left_model": left_model,
                    "right_model": right_model,
                    "sample_count": int(diff_pinball.shape[0]),
                    "basin_count": int(len(set(str(value) for value in left["basin_id"]))),
                    "mean_pinball_diff": _safe_mean(diff_pinball),
                    "q50_mae_diff": _safe_mean(diff_q50),
                    "q05_q95_cov_diff": _safe_mean(diff_cov),
                    "q05_q95_width_diff": _safe_mean(diff_width),
                    "left_better_count": int(np.sum(diff_pinball < 0.0)),
                    "left_better_pct": float(np.mean(diff_pinball < 0.0)) if diff_pinball.size else math.nan,
                })
    return rows


def _paired_basin_rows(basin_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    index = _basin_metrics_index(basin_rows)
    seeds = sorted({int(row["seed"]) for row in basin_rows})
    for seed in seeds:
        for tail_definition in P99_TAIL_DEFINITIONS:
            basins = sorted({row["basin_id"] for row in basin_rows
                             if int(row["seed"]) == seed and row["tail_definition"] == tail_definition})
            for left_model, right_model in COMPARISONS:
                diffs = defaultdict(list)
                for basin in basins:
                    left = index.get((seed, left_model, tail_definition, basin))
                    right = index.get((seed, right_model, tail_definition, basin))
                    if left is None or right is None:
                        continue
                    for metric in PAIR_METRICS:
                        diffs[metric].append(float(left[metric]) - float(right[metric]))

                pinball_diff = np.asarray(diffs["mean_pinball"], dtype=np.float64)
                rows.append({
                    "level": "basin",
                    "seed": seed,
                    "tail_definition": tail_definition,
                    "left_model": left_model,
                    "right_model": right_model,
                    "sample_count": "",
                    "basin_count": int(pinball_diff.shape[0]),
                    "mean_pinball_diff": _safe_mean(pinball_diff),
                    "q50_mae_diff": _safe_mean(np.asarray(diffs["q50_mae"], dtype=np.float64)),
                    "q05_q95_cov_diff": _safe_mean(np.asarray(diffs["q05_q95_cov"], dtype=np.float64)),
                    "q05_q95_width_diff": _safe_mean(np.asarray(diffs["q05_q95_width"], dtype=np.float64)),
                    "left_better_count": int(np.sum(pinball_diff < 0.0)),
                    "left_better_pct": float(np.mean(pinball_diff < 0.0)) if pinball_diff.size else math.nan,
                })
    return rows


def _top_basin_contributors(sample_metrics_by_key: dict[tuple[int, str, str], dict[str, np.ndarray]],
                            output_rows: int = 20) -> list[dict[str, Any]]:
    rows = []
    for tail_definition in P99_TAIL_DEFINITIONS:
        for left_model, right_model in BOOTSTRAP_COMPARISONS:
            basin_contrib: dict[str, list[float]] = defaultdict(list)
            for seed in sorted({key[0] for key in sample_metrics_by_key}):
                left = sample_metrics_by_key[(seed, left_model, tail_definition)]
                right = sample_metrics_by_key[(seed, right_model, tail_definition)]
                diff = left["mean_pinball"] - right["mean_pinball"]
                for basin, value in zip(left["basin_id"], diff):
                    if math.isfinite(float(value)):
                        basin_contrib[str(basin)].append(float(value))

            basin_rows = []
            for basin, values in basin_contrib.items():
                values_array = np.asarray(values, dtype=np.float64)
                basin_rows.append({
                    "tail_definition": tail_definition,
                    "left_model": left_model,
                    "right_model": right_model,
                    "basin_id": basin,
                    "sample_count": int(values_array.shape[0]),
                    "mean_pinball_diff_mean": float(np.mean(values_array)),
                    "mean_pinball_diff_sum": float(np.sum(values_array)),
                })

            for direction, sorted_rows in [
                ("improvement", sorted(basin_rows, key=lambda row: row["mean_pinball_diff_sum"])),
                ("worse", sorted(basin_rows, key=lambda row: row["mean_pinball_diff_sum"], reverse=True)),
            ]:
                for rank, row in enumerate(sorted_rows[:output_rows], start=1):
                    rows.append({**row, "direction": direction, "rank": rank})
    return rows


def _concentration_summary(sample_metrics_by_key: dict[tuple[int, str, str], dict[str, np.ndarray]],
                           left_model: str,
                           right_model: str,
                           tail_definition: str) -> dict[str, Any]:
    basin_sums: dict[str, float] = defaultdict(float)
    total_diff = 0.0
    for seed in sorted({key[0] for key in sample_metrics_by_key}):
        left = sample_metrics_by_key[(seed, left_model, tail_definition)]
        right = sample_metrics_by_key[(seed, right_model, tail_definition)]
        diff = left["mean_pinball"] - right["mean_pinball"]
        total_diff += _safe_sum(diff)
        for basin, value in zip(left["basin_id"], diff):
            if math.isfinite(float(value)):
                basin_sums[str(basin)] += float(value)

    if total_diff >= 0.0:
        return {
            "left_model": left_model,
            "right_model": right_model,
            "tail_definition": tail_definition,
            "total_mean_pinball_diff_sum": total_diff,
            "basins_needed_for_net_improvement": math.nan,
            "concentrated_fewer_than_10_basins": False,
        }

    needed = -total_diff
    cumulative = 0.0
    basins_needed = 0
    for value in sorted((-value for value in basin_sums.values() if value < 0.0), reverse=True):
        cumulative += value
        basins_needed += 1
        if cumulative >= needed:
            break
    return {
        "left_model": left_model,
        "right_model": right_model,
        "tail_definition": tail_definition,
        "total_mean_pinball_diff_sum": total_diff,
        "basins_needed_for_net_improvement": basins_needed,
        "concentrated_fewer_than_10_basins": basins_needed < 10,
    }


def _bootstrap_summary(basin_rows: list[dict[str, Any]], bootstrap_samples: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(RNG_SEED)
    index = _basin_metrics_index(basin_rows)
    rows = []
    seed_values = sorted({int(row["seed"]) for row in basin_rows})
    seed_groups: list[int | str] = [*seed_values, "all"]

    for seed_group in seed_groups:
        for tail_definition in P99_TAIL_DEFINITIONS:
            for left_model, right_model in BOOTSTRAP_COMPARISONS:
                if seed_group == "all":
                    units = sorted({(int(row["seed"]), row["basin_id"]) for row in basin_rows
                                    if row["tail_definition"] == tail_definition})
                else:
                    units = sorted({(int(row["seed"]), row["basin_id"]) for row in basin_rows
                                    if int(row["seed"]) == seed_group
                                    and row["tail_definition"] == tail_definition})

                paired_units = []
                for seed, basin in units:
                    left = index.get((seed, left_model, tail_definition, basin))
                    right = index.get((seed, right_model, tail_definition, basin))
                    if left is not None and right is not None:
                        paired_units.append((left, right))

                if not paired_units:
                    continue

                for metric in PAIR_METRICS:
                    diffs = np.asarray([float(left[metric]) - float(right[metric])
                                        for left, right in paired_units], dtype=np.float64)
                    diffs = diffs[np.isfinite(diffs)]
                    if diffs.size == 0:
                        continue
                    boot_means = np.empty(bootstrap_samples, dtype=np.float64)
                    for idx in range(bootstrap_samples):
                        sampled = rng.choice(diffs, size=diffs.size, replace=True)
                        boot_means[idx] = np.mean(sampled)
                    rows.append({
                        "tail_definition": tail_definition,
                        "seed": seed_group,
                        "left_model": left_model,
                        "right_model": right_model,
                        "metric": metric,
                        "n_units": int(diffs.size),
                        "observed_mean_diff": float(np.mean(diffs)),
                        "ci_low": float(np.percentile(boot_means, 2.5)),
                        "ci_high": float(np.percentile(boot_means, 97.5)),
                        "bootstrap_samples": bootstrap_samples,
                    })
    return rows


def _print_summary(metric_rows: list[dict[str, Any]],
                   paired_rows: list[dict[str, Any]],
                   bootstrap_rows: list[dict[str, Any]],
                   concentration_rows: list[dict[str, Any]]) -> None:
    def _aggregate_metric(tail_definition: str, model: str, metric: str) -> float:
        values = np.asarray([float(row[metric]) for row in metric_rows
                             if row["tail_definition"] == tail_definition and row["model"] == model],
                            dtype=np.float64)
        return _safe_mean(values)

    print("global p99_p100 mean_pinball by model:")
    for model in ["classicallstm", "quantumlstm", "quantumlstm_frozen", "randomfeaturelstm", "randompairfeaturelstm"]:
        print(f"  {model}: {_format_float(_aggregate_metric('global_p99_p100', model, 'mean_pinball'))}")

    print()
    print("within-basin p99_p100 mean_pinball by model:")
    for model in ["classicallstm", "quantumlstm", "quantumlstm_frozen", "randomfeaturelstm", "randompairfeaturelstm"]:
        print(f"  {model}: {_format_float(_aggregate_metric('basin_p99_p100', model, 'mean_pinball'))}")

    print()
    for tail_definition in P99_TAIL_DEFINITIONS:
        for right_model in ["classicallstm", "randomfeaturelstm", "randompairfeaturelstm"]:
            rows = [row for row in paired_rows
                    if row["level"] == "basin"
                    and row["tail_definition"] == tail_definition
                    and row["left_model"] == "quantumlstm"
                    and row["right_model"] == right_model]
            total_better = sum(int(row["left_better_count"]) for row in rows)
            total_basins = sum(int(row["basin_count"]) for row in rows)
            pct = total_better / total_basins if total_basins else math.nan
            print(f"{tail_definition}: quantumlstm beats {right_model} in "
                  f"{total_better}/{total_basins} basin-seed pairs ({_format_float(pct)})")

    print()
    for row in concentration_rows:
        if row["left_model"] == "quantumlstm" and row["tail_definition"] == "global_p99_p100":
            print(f"concentration {row['left_model']} - {row['right_model']}: "
                  f"basins_needed={row['basins_needed_for_net_improvement']}, "
                  f"fewer_than_10={row['concentrated_fewer_than_10_basins']}")

    print()
    print("bootstrap all-seed 95% CI for basin-level mean_pinball difference; negative means left model is better:")
    for row in bootstrap_rows:
        if row["seed"] == "all" and row["metric"] == "mean_pinball":
            print(f"  {row['tail_definition']} {row['left_model']} - {row['right_model']}: "
                  f"{_format_float(row['observed_mean_diff'])} "
                  f"[{_format_float(row['ci_low'])}, {_format_float(row['ci_high'])}]")

    global_q = _aggregate_metric("global_p99_p100", "quantumlstm", "mean_pinball")
    global_others = [_aggregate_metric("global_p99_p100", model, "mean_pinball")
                     for model in ["classicallstm", "quantumlstm_frozen", "randomfeaturelstm", "randompairfeaturelstm"]]
    basin_q = _aggregate_metric("basin_p99_p100", "quantumlstm", "mean_pinball")
    basin_others = [_aggregate_metric("basin_p99_p100", model, "mean_pinball")
                    for model in ["classicallstm", "quantumlstm_frozen", "randomfeaturelstm", "randompairfeaturelstm"]]
    global_win = all(global_q < value for value in global_others)
    basin_win = all(basin_q < value for value in basin_others)

    ci_rows = [row for row in bootstrap_rows
               if row["seed"] == "all"
               and row["metric"] == "mean_pinball"
               and row["left_model"] == "quantumlstm"]
    cis_below_zero = all(float(row["ci_high"]) < 0.0 for row in ci_rows)

    print()
    print(f"does quantumlstm still win global p99_p100: {global_win}")
    print(f"does quantumlstm win within-basin p99_p100: {basin_win}")
    print(f"bootstrap CIs all below zero for quantumlstm comparisons: {cis_below_zero}")
    print("tail-signal judgment: "
          f"{'defensible enough for an architecture test' if global_win and basin_win and cis_below_zero else 'not robust enough by this audit'}")


def _metric_columns() -> list[str]:
    return [
        "model",
        "seed",
        "tail_definition",
        "tail_scope",
        "tail_bin",
        "sample_count",
        "basin_count",
        "mean_pinball",
        "q50_mae",
        "q05_q95_cov",
        "q10_q90_cov",
        "q05_q95_width",
        "q10_q90_width",
        "coverage_error_90",
        "coverage_error_80",
    ]


def _basin_columns() -> list[str]:
    return [
        "model",
        "seed",
        "tail_definition",
        "basin_id",
        "sample_count",
        "basin_count",
        "mean_pinball",
        "q50_mae",
        "q05_q95_cov",
        "q10_q90_cov",
        "q05_q95_width",
        "q10_q90_width",
        "coverage_error_90",
        "coverage_error_80",
    ]


def _paired_columns() -> list[str]:
    return [
        "level",
        "seed",
        "tail_definition",
        "left_model",
        "right_model",
        "sample_count",
        "basin_count",
        "mean_pinball_diff",
        "q50_mae_diff",
        "q05_q95_cov_diff",
        "q05_q95_width_diff",
        "left_better_count",
        "left_better_pct",
    ]


def _top_columns() -> list[str]:
    return [
        "tail_definition",
        "left_model",
        "right_model",
        "basin_id",
        "sample_count",
        "mean_pinball_diff_mean",
        "mean_pinball_diff_sum",
        "direction",
        "rank",
    ]


def _bootstrap_columns() -> list[str]:
    return [
        "tail_definition",
        "seed",
        "left_model",
        "right_model",
        "metric",
        "n_units",
        "observed_mean_diff",
        "ci_low",
        "ci_high",
        "bootstrap_samples",
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-csv", type=Path,
                        default=Path("experiments/results/full_camels_random_feature_ablation_metrics.csv"))
    parser.add_argument("--period", choices=["train", "validation", "test"], default="validation")
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/results"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    args = parser.parse_args()

    run_dirs = _read_run_dirs_from_csv(args.runs_csv)
    if not run_dirs:
        raise ValueError("No run directories found.")

    run_data = []
    for run_dir in run_dirs:
        print(f"evaluating {run_dir}")
        run_data.append(_collect_run(run_dir=run_dir, period=args.period, batch_size=args.batch_size))

    first_by_seed = {}
    for run in run_data:
        first_by_seed.setdefault(run["seed"], run)
    masks_by_seed = {
        seed: _tail_masks(run["observed"], run["basin_id"])
        for seed, run in first_by_seed.items()
    }

    metric_rows, basin_rows, sample_metrics_by_key = _metrics_by_seed_rows(run_data, masks_by_seed)
    sample_pair_rows = _paired_sample_rows(sample_metrics_by_key)
    basin_pair_rows = _paired_basin_rows(basin_rows)
    paired_rows = sample_pair_rows + basin_pair_rows
    top_rows = _top_basin_contributors(sample_metrics_by_key)
    bootstrap_rows = _bootstrap_summary(basin_rows, args.bootstrap_samples)
    concentration_rows = [
        _concentration_summary(sample_metrics_by_key, "quantumlstm", "classicallstm", "global_p99_p100"),
        _concentration_summary(sample_metrics_by_key, "quantumlstm", "randomfeaturelstm", "global_p99_p100"),
    ]

    metrics_path = args.output_dir / "extreme_tail_metrics_by_seed.csv"
    basin_path = args.output_dir / "extreme_tail_basin_metrics.csv"
    paired_path = args.output_dir / "extreme_tail_paired_differences.csv"
    top_path = args.output_dir / "extreme_tail_top_basin_contributors.csv"
    bootstrap_path = args.output_dir / "extreme_tail_bootstrap_summary.csv"

    _write_csv(metrics_path, metric_rows, _metric_columns())
    _write_csv(basin_path, basin_rows, _basin_columns())
    _write_csv(paired_path, paired_rows, _paired_columns())
    _write_csv(top_path, top_rows, _top_columns())
    _write_csv(bootstrap_path, bootstrap_rows, _bootstrap_columns())

    print()
    print(f"metrics csv: {metrics_path}")
    print(f"basin metrics csv: {basin_path}")
    print(f"paired differences csv: {paired_path}")
    print(f"top basin contributors csv: {top_path}")
    print(f"bootstrap summary csv: {bootstrap_path}")
    print()
    _print_summary(metric_rows, paired_rows, bootstrap_rows, concentration_rows)
    print()
    print("Assumptions:")
    print("  basin ids are read from dataset.lookup_table in dataloader order.")
    print("  p99_p100 thresholds are fixed before comparison from validation observations.")
    print("  global bins use global validation observation percentile ranks.")
    print("  basin bins use within-basin validation observation percentile ranks.")
    print("  metrics are physical QObs(mm/d) after the saved train_data scaler inverse transform.")
    print("  no RegressionTester export path is used.")


if __name__ == "__main__":
    main()
