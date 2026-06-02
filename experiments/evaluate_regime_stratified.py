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


FLOW_BIN_DEFINITIONS = [
    ("p00_p50", 0.0, 0.50, True, True),
    ("p50_p80", 0.50, 0.80, False, True),
    ("p80_p90", 0.80, 0.90, False, True),
    ("p90_p95", 0.90, 0.95, False, True),
    ("p95_p99", 0.95, 0.99, False, True),
    ("p99_p100", 0.99, 1.00, False, True),
]

UPPER_FLOW_REGIMES = {"p90_p95", "p95_p99", "p99_p100", "global_observed_ge_p90"}
QUANTUM_MODEL_LABELS = {"quantumlstm", "quantumlstm_frozen"}
SUMMARY_METRICS = [
    "mean_pinball",
    "q50_mae",
    "q05_q95_cov",
    "q10_q90_cov",
    "q05_q95_width",
    "q10_q90_width",
    "coverage_error_90",
    "coverage_error_80",
    "crossing_rate",
]
RANK_METRICS = ["mean_pinball", "q50_mae", "coverage_error_90"]
ATTRIBUTE_COLUMNS = {
    "aridity": "aridity",
    "frac_snow": "frac_snow",
    "baseflow_index": "baseflow_index",
    "runoff_ratio": "runoff_ratio",
    "basin_area": "area_gages2",
}


def _predict_last_n(cfg: Config) -> int:
    predict_last_n = cfg.predict_last_n
    if isinstance(predict_last_n, int):
        return predict_last_n
    if len(predict_last_n) != 1:
        raise ValueError("This evaluator currently supports a single validation frequency.")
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


def _safe_mean(values: list[float]) -> float:
    finite = np.asarray([value for value in values if math.isfinite(value)], dtype=np.float64)
    if finite.size == 0:
        return math.nan
    return float(np.mean(finite))


def _safe_std(values: list[float]) -> float:
    finite = np.asarray([value for value in values if math.isfinite(value)], dtype=np.float64)
    if finite.size < 2:
        return 0.0 if finite.size == 1 else math.nan
    return float(np.std(finite, ddof=1))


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


def _find_attribute_dir(data_dir: Path) -> Path | None:
    candidates = []
    for parent in [data_dir, *data_dir.parents]:
        candidates.append(parent / "camels_attributes_v2.0")
    for candidate in candidates:
        if candidate.exists() and candidate.is_dir() and any(candidate.glob("camels_*.txt")):
            return candidate
    return None


def _load_camels_attributes(data_dir: Path) -> tuple[dict[str, dict[str, float]], list[str]]:
    attribute_dir = _find_attribute_dir(data_dir)
    if attribute_dir is None:
        return {}, ["CAMELS attribute directory not found; attribute regimes skipped."]

    attributes: dict[str, dict[str, float]] = defaultdict(dict)
    warnings = []
    for path in sorted(attribute_dir.glob("camels_*.txt")):
        with path.open("r", newline="", encoding="utf-8") as fp:
            reader = csv.DictReader(fp, delimiter=";")
            if reader.fieldnames is None or "gauge_id" not in reader.fieldnames:
                continue
            for row in reader:
                basin = row["gauge_id"]
                for key, value in row.items():
                    if key == "gauge_id":
                        continue
                    try:
                        attributes[basin][key] = float(value)
                    except (TypeError, ValueError):
                        continue

    missing_columns = [column for column in ATTRIBUTE_COLUMNS.values()
                       if not any(column in values for values in attributes.values())]
    if missing_columns:
        warnings.append(f"Missing CAMELS attribute columns skipped: {missing_columns}")
    return dict(attributes), warnings


def _collect_run(run_dir: Path, period: str, batch_size: int) -> dict[str, Any]:
    cfg = Config(run_dir / "config.yml")
    if len(cfg.target_variables) != 1:
        raise ValueError("This evaluator currently expects one target variable.")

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

    if basin_ids_array.shape[0] != y_all.shape[0]:
        raise RuntimeError("Basin id count does not match flattened validation sample count.")

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "run_dir": str(run_dir),
        "checkpoint": checkpoint.name,
        "cfg": cfg,
        "model": _model_label(cfg),
        "seed": cfg.as_dict().get("seed"),
        "period": period,
        "target_variable": cfg.target_variables[0],
        "quantiles": cfg.quantiles,
        "quantile_names": [f"q{q:g}" for q in cfg.quantiles],
        "predict_last_n": predict_last_n,
        "y_hat": y_hat_all,
        "y": y_all,
        "basin_ids": basin_ids_array,
        "data_dir": Path(cfg.data_dir),
    }


def _basin_value_terciles(values_by_basin: dict[str, float]) -> dict[str, str]:
    basins = []
    values = []
    for basin, value in values_by_basin.items():
        if math.isfinite(value):
            basins.append(basin)
            values.append(value)
    if len(values) < 3:
        return {}

    ranks = _percentile_ranks(np.asarray(values, dtype=np.float64))
    labels = {}
    for basin, rank in zip(basins, ranks):
        if rank <= 1.0 / 3.0:
            labels[basin] = "low_tercile"
        elif rank <= 2.0 / 3.0:
            labels[basin] = "middle_tercile"
        else:
            labels[basin] = "high_tercile"
    return labels


def _basin_observation_stats(observed: np.ndarray, basin_ids: np.ndarray) -> dict[str, dict[str, float]]:
    values_by_basin: dict[str, list[float]] = defaultdict(list)
    for basin, value in zip(basin_ids, observed):
        if math.isfinite(float(value)):
            values_by_basin[str(basin)].append(float(value))

    stats = {}
    for basin, values_list in values_by_basin.items():
        values = np.asarray(values_list, dtype=np.float64)
        q10 = float(np.percentile(values, 10))
        q90 = float(np.percentile(values, 90))
        stats[basin] = {
            "mean_flow": float(np.mean(values)),
            "high_flow_frequency": float(np.mean(values >= q90)),
            "low_flow_frequency": float(np.mean(values <= q10)),
        }
    return stats


def _mask_from_basin_labels(basin_ids: np.ndarray, labels: dict[str, str], wanted_label: str) -> np.ndarray:
    return np.asarray([labels.get(str(basin)) == wanted_label for basin in basin_ids], dtype=bool)


def _build_regime_masks(run_data: dict[str, Any],
                        attributes: dict[str, dict[str, float]]) -> tuple[list[dict[str, Any]], list[str]]:
    observed = run_data["y"]
    basin_ids = run_data["basin_ids"]
    valid_obs = np.isfinite(observed)
    regimes = [{
        "regime_type": "aggregate",
        "regime_name": "all_validation",
        "mask": np.ones(observed.shape, dtype=bool),
    }]

    ranks = _percentile_ranks(observed)
    for name, low, high, include_low, include_high in FLOW_BIN_DEFINITIONS:
        mask = np.isfinite(ranks)
        mask &= ranks >= low if include_low else ranks > low
        mask &= ranks <= high if include_high else ranks < high
        regimes.append({"regime_type": "flow_percentile", "regime_name": name, "mask": mask})

    finite_observed = observed[valid_obs]
    if finite_observed.size:
        global_p90 = float(np.percentile(finite_observed, 90))
        regimes.append({
            "regime_type": "global_subset",
            "regime_name": "global_observed_ge_p90",
            "mask": valid_obs & (observed >= global_p90),
        })

    basin_stats = _basin_observation_stats(observed, basin_ids)
    empirical_regimes = {
        "basin_mean_validation_flow": "mean_flow",
        "basin_high_flow_frequency": "high_flow_frequency",
        "basin_low_flow_frequency": "low_flow_frequency",
    }
    for regime_type, stat_key in empirical_regimes.items():
        values_by_basin = {basin: stats[stat_key] for basin, stats in basin_stats.items()}
        labels = _basin_value_terciles(values_by_basin)
        for label in ["low_tercile", "middle_tercile", "high_tercile"]:
            regimes.append({
                "regime_type": regime_type,
                "regime_name": label,
                "mask": _mask_from_basin_labels(basin_ids, labels, label),
            })

    warnings = []
    if attributes:
        for regime_name, attribute_column in ATTRIBUTE_COLUMNS.items():
            values_by_basin = {
                basin: values.get(attribute_column, math.nan)
                for basin, values in attributes.items()
                if basin in set(str(value) for value in basin_ids)
            }
            labels = _basin_value_terciles(values_by_basin)
            if not labels:
                warnings.append(f"Attribute regime {regime_name} skipped; no finite values found.")
                continue
            for label in ["low_tercile", "middle_tercile", "high_tercile"]:
                regimes.append({
                    "regime_type": f"attribute_{regime_name}",
                    "regime_name": label,
                    "mask": _mask_from_basin_labels(basin_ids, labels, label),
                })
    else:
        warnings.append("Attribute regimes skipped; no CAMELS attributes loaded.")

    return regimes, warnings


def _compute_group_metrics(y_hat: np.ndarray,
                           observed: np.ndarray,
                           quantiles: list[float],
                           group_mask: np.ndarray) -> dict[str, Any]:
    q05_idx = _get_quantile_index(quantiles, 0.05)
    q10_idx = _get_quantile_index(quantiles, 0.1)
    q50_idx = _get_quantile_index(quantiles, 0.5)
    q90_idx = _get_quantile_index(quantiles, 0.9)
    q95_idx = _get_quantile_index(quantiles, 0.95)

    prediction_mask = np.all(np.isfinite(y_hat), axis=1)
    valid_mask = group_mask & np.isfinite(observed) & prediction_mask
    raw_group_count = int(np.sum(group_mask))
    sample_count = int(np.sum(valid_mask))

    result: dict[str, Any] = {
        "raw_group_count": raw_group_count,
        "sample_count": sample_count,
        "finite_prediction_count": int(np.sum(group_mask & prediction_mask) * y_hat.shape[1]),
    }
    for quantile in quantiles:
        result[_quantile_column_name(quantile)] = math.nan

    if sample_count == 0:
        result.update({
            "mean_pinball": math.nan,
            "q50_mae": math.nan,
            "q05_q95_cov": math.nan,
            "q10_q90_cov": math.nan,
            "q05_q95_width": math.nan,
            "q10_q90_width": math.nan,
            "coverage_error_90": math.nan,
            "coverage_error_80": math.nan,
            "crossing_rate": math.nan,
            "crossing_count": 0,
            "crossing_total": 0,
        })
        return result

    y_group = observed[valid_mask]
    y_hat_group = y_hat[valid_mask]
    quantile_array = np.asarray(quantiles, dtype=np.float64).reshape(1, -1)
    error = y_group.reshape(-1, 1) - y_hat_group
    pinball = np.maximum(quantile_array * error, (quantile_array - 1.0) * error)
    pinball_by_quantile = np.mean(pinball, axis=0)

    q05_q95_cov = float(np.mean((y_group >= y_hat_group[:, q05_idx]) & (y_group <= y_hat_group[:, q95_idx])))
    q10_q90_cov = float(np.mean((y_group >= y_hat_group[:, q10_idx]) & (y_group <= y_hat_group[:, q90_idx])))
    crossings = y_hat_group[:, :-1] > y_hat_group[:, 1:]
    crossing_count = int(np.sum(crossings))
    crossing_total = int(crossings.size)

    result.update({
        "mean_pinball": float(np.mean(pinball_by_quantile)),
        "q50_mae": float(np.mean(np.abs(y_hat_group[:, q50_idx] - y_group))),
        "q05_q95_cov": q05_q95_cov,
        "q10_q90_cov": q10_q90_cov,
        "q05_q95_width": float(np.mean(y_hat_group[:, q95_idx] - y_hat_group[:, q05_idx])),
        "q10_q90_width": float(np.mean(y_hat_group[:, q90_idx] - y_hat_group[:, q10_idx])),
        "coverage_error_90": abs(q05_q95_cov - 0.90),
        "coverage_error_80": abs(q10_q90_cov - 0.80),
        "crossing_rate": crossing_count / crossing_total if crossing_total else math.nan,
        "crossing_count": crossing_count,
        "crossing_total": crossing_total,
    })
    for quantile, value in zip(quantiles, pinball_by_quantile):
        result[_quantile_column_name(quantile)] = float(value)
    return result


def _evaluate_run(run_dir: Path,
                  period: str,
                  batch_size: int,
                  attributes: dict[str, dict[str, float]]) -> tuple[list[dict[str, Any]], list[str]]:
    run_data = _collect_run(run_dir=run_dir, period=period, batch_size=batch_size)
    regimes, regime_warnings = _build_regime_masks(run_data, attributes)
    rows = []
    for regime in regimes:
        metrics = _compute_group_metrics(y_hat=run_data["y_hat"],
                                         observed=run_data["y"],
                                         quantiles=run_data["quantiles"],
                                         group_mask=regime["mask"])
        rows.append({
            "model": run_data["model"],
            "seed": run_data["seed"],
            "run_dir": run_data["run_dir"],
            "checkpoint": run_data["checkpoint"],
            "period": run_data["period"],
            "target_variable": run_data["target_variable"],
            "regime_type": regime["regime_type"],
            "regime_name": regime["regime_name"],
            **metrics,
        })
    return rows, regime_warnings


def _build_summary_rows(rows: list[dict[str, Any]], min_rank_samples: int) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["regime_type"], row["regime_name"], row["model"])].append(row)

    summary_rows = []
    for (regime_type, regime_name, model), model_rows in grouped.items():
        summary = {
            "regime_type": regime_type,
            "regime_name": regime_name,
            "model": model,
            "n_seeds": len({row["seed"] for row in model_rows}),
            "sample_count_mean": _safe_mean([float(row["sample_count"]) for row in model_rows]),
            "sample_count_min": int(min(row["sample_count"] for row in model_rows)),
        }
        for metric in SUMMARY_METRICS:
            values = [float(row[metric]) for row in model_rows]
            summary[f"{metric}_mean"] = _safe_mean(values)
            summary[f"{metric}_std"] = _safe_std(values)
        summary_rows.append(summary)

    by_regime: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in summary_rows:
        by_regime[(row["regime_type"], row["regime_name"])].append(row)

    for regime_rows in by_regime.values():
        enough_samples = [row for row in regime_rows if row["sample_count_min"] >= min_rank_samples]
        for metric in RANK_METRICS:
            rank_key = f"rank_{metric}"
            for row in regime_rows:
                row[rank_key] = ""
            ranked = sorted([row for row in enough_samples if math.isfinite(row[f"{metric}_mean"])],
                            key=lambda row: row[f"{metric}_mean"])
            for rank, row in enumerate(ranked, start=1):
                row[rank_key] = rank

        for row in regime_rows:
            row["rank_upper_tail_mean_pinball"] = ""
        if regime_rows[0]["regime_name"] in UPPER_FLOW_REGIMES:
            ranked = sorted([row for row in enough_samples if math.isfinite(row["mean_pinball_mean"])],
                            key=lambda row: row["mean_pinball_mean"])
            for rank, row in enumerate(ranked, start=1):
                row["rank_upper_tail_mean_pinball"] = rank

    return sorted(summary_rows, key=lambda row: (row["regime_type"], row["regime_name"], row["model"]))


def _best_summary_model(summary_rows: list[dict[str, Any]],
                        regime_type: str,
                        regime_name: str,
                        metric: str,
                        min_rank_samples: int) -> dict[str, Any] | None:
    candidates = [
        row for row in summary_rows
        if row["regime_type"] == regime_type
        and row["regime_name"] == regime_name
        and row["sample_count_min"] >= min_rank_samples
        and math.isfinite(row[f"{metric}_mean"])
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda row: row[f"{metric}_mean"])


def _consistent_seed_winners(rows: list[dict[str, Any]], min_rank_samples: int) -> dict[tuple[str, str], dict[str, int]]:
    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["sample_count"] >= min_rank_samples and math.isfinite(float(row["mean_pinball"])):
            grouped[(row["regime_type"], row["regime_name"], int(row["seed"]))].append(row)

    winner_counts: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for (regime_type, regime_name, _), group_rows in grouped.items():
        winner = min(group_rows, key=lambda row: float(row["mean_pinball"]))
        winner_counts[(regime_type, regime_name)][winner["model"]] += 1
    return {key: dict(value) for key, value in winner_counts.items()}


def _print_console_summary(rows: list[dict[str, Any]], summary_rows: list[dict[str, Any]], min_rank_samples: int) -> None:
    aggregate_best = _best_summary_model(summary_rows, "aggregate", "all_validation", "mean_pinball", min_rank_samples)
    if aggregate_best is not None:
        print("best aggregate mean_pinball:")
        print(f"  {aggregate_best['model']} = {_format_float(aggregate_best['mean_pinball_mean'])}")

    print()
    print("best mean_pinball by observed-flow percentile bin:")
    random_upper_ranks = []
    for regime_name, *_ in FLOW_BIN_DEFINITIONS:
        best = _best_summary_model(summary_rows, "flow_percentile", regime_name, "mean_pinball", min_rank_samples)
        random_row = next((row for row in summary_rows
                           if row["regime_type"] == "flow_percentile"
                           and row["regime_name"] == regime_name
                           and row["model"] == "randomfeaturelstm"), None)
        random_rank = random_row["rank_mean_pinball"] if random_row is not None else ""
        if regime_name in UPPER_FLOW_REGIMES and random_rank != "":
            random_upper_ranks.append(int(random_rank))
        if best is None:
            print(f"  {regime_name}: not ranked")
        else:
            print(f"  {regime_name}: {best['model']} = {_format_float(best['mean_pinball_mean'])}"
                  f" (randomfeaturelstm rank: {random_rank})")

    loses_upper_tail = bool(random_upper_ranks) and any(rank > 1 for rank in random_upper_ranks)
    print()
    print(f"randomfeaturelstm loses at least one upper-tail flow bin: {loses_upper_tail}")

    lower_common_bins = {"p00_p50", "p50_p80", "p80_p90"}
    random_lower_wins = 0
    random_upper_wins = 0
    for row in summary_rows:
        if row["regime_type"] != "flow_percentile" or row["model"] != "randomfeaturelstm":
            continue
        if row["rank_mean_pinball"] == 1 and row["regime_name"] in lower_common_bins:
            random_lower_wins += 1
        if row["rank_mean_pinball"] == 1 and row["regime_name"] in UPPER_FLOW_REGIMES:
            random_upper_wins += 1
    print(f"randomfeaturelstm lower/common-flow bin wins: {random_lower_wins}/3")
    print(f"randomfeaturelstm upper-tail bin wins: {random_upper_wins}/3")

    winner_counts = _consistent_seed_winners(rows, min_rank_samples)
    quantum_consistent = []
    for (regime_type, regime_name), counts in sorted(winner_counts.items()):
        for model in sorted(QUANTUM_MODEL_LABELS):
            if counts.get(model, 0) >= 2:
                summary_best = _best_summary_model(summary_rows, regime_type, regime_name, "mean_pinball",
                                                   min_rank_samples)
                quantum_consistent.append((regime_type, regime_name, model, counts[model],
                                           summary_best["model"] if summary_best else ""))

    print()
    if quantum_consistent:
        print("quantum model mean_pinball wins in at least 2 of 3 seeds:")
        for regime_type, regime_name, model, wins, summary_best_model in quantum_consistent:
            print(f"  {regime_type}/{regime_name}: {model} won {wins}/3 seeds"
                  f"; aggregate best={summary_best_model}")
    else:
        print("quantum model mean_pinball wins in at least 2 of 3 seeds: none")

    defensible = [item for item in quantum_consistent if item[2] == item[4]]
    print(f"defensible quantum regime-specific advantage by this diagnostic: {bool(defensible)}")


def _summary_columns() -> list[str]:
    columns = ["regime_type", "regime_name", "model", "n_seeds", "sample_count_mean", "sample_count_min"]
    for metric in SUMMARY_METRICS:
        columns.extend([f"{metric}_mean", f"{metric}_std"])
    columns.extend(["rank_mean_pinball", "rank_q50_mae", "rank_coverage_error_90", "rank_upper_tail_mean_pinball"])
    return columns


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="*", type=Path)
    parser.add_argument("--runs-csv", type=Path,
                        default=Path("experiments/results/full_camels_random_feature_ablation_metrics.csv"))
    parser.add_argument("--period", choices=["train", "validation", "test"], default="validation")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--min-rank-samples", type=int, default=30)
    parser.add_argument("--by-seed-csv", type=Path,
                        default=Path("experiments/results/full_camels_regime_metrics_by_seed.csv"))
    parser.add_argument("--summary-csv", type=Path,
                        default=Path("experiments/results/full_camels_regime_metrics_summary.csv"))
    args = parser.parse_args()

    run_dirs = args.run_dirs if args.run_dirs else _read_run_dirs_from_csv(args.runs_csv)
    if not run_dirs:
        raise ValueError("No run directories provided or found in CSV.")

    first_cfg = Config(run_dirs[0] / "config.yml")
    attributes, attribute_warnings = _load_camels_attributes(Path(first_cfg.data_dir))
    if attributes:
        print(f"loaded CAMELS attributes for {len(attributes)} basins")
    for warning in attribute_warnings:
        print(f"warning: {warning}")

    all_rows = []
    all_warnings = set()
    for run_dir in run_dirs:
        print(f"evaluating {run_dir}")
        rows, warnings = _evaluate_run(run_dir=run_dir,
                                       period=args.period,
                                       batch_size=args.batch_size,
                                       attributes=attributes)
        all_rows.extend(rows)
        all_warnings.update(warnings)

    quantiles = Config(run_dirs[0] / "config.yml").quantiles
    by_seed_columns = [
        "model",
        "seed",
        "run_dir",
        "checkpoint",
        "period",
        "target_variable",
        "regime_type",
        "regime_name",
        "raw_group_count",
        "sample_count",
        "finite_prediction_count",
        "mean_pinball",
        "q50_mae",
        "q05_q95_cov",
        "q10_q90_cov",
        "q05_q95_width",
        "q10_q90_width",
        "coverage_error_90",
        "coverage_error_80",
        "crossing_rate",
        "crossing_count",
        "crossing_total",
    ] + [_quantile_column_name(quantile) for quantile in quantiles]

    summary_rows = _build_summary_rows(all_rows, args.min_rank_samples)

    _write_csv(args.by_seed_csv, all_rows, by_seed_columns)
    _write_csv(args.summary_csv, summary_rows, _summary_columns())

    print()
    print(f"by-seed csv: {args.by_seed_csv}")
    print(f"summary csv: {args.summary_csv}")
    for warning in sorted(all_warnings):
        print(f"warning: {warning}")
    print()
    _print_console_summary(all_rows, summary_rows, args.min_rank_samples)
    print()
    print("Assumptions:")
    print("  basin ids are read from dataset.lookup_table in dataloader order.")
    print("  flow percentile bins use percentile ranks of finite physical validation observations per run.")
    print("  physical metrics use the saved train_data scaler through the quantile-aware evaluator helper.")
    print("  no RegressionTester export path is used.")


if __name__ == "__main__":
    main()
