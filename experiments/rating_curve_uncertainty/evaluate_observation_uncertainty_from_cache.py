from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate_observation_uncertainty import (
    DEFAULT_SCENARIO_FILE,
    RunData,
    _apply_scenario,
    _coverage,
    _event_metrics,
    _event_summary,
    _get_quantile_index,
    _load_scenario_config,
    _load_training_observations,
    _metric_context,
    _overall_metrics,
    _per_basin_metrics,
    _pinball,
    _quantile_label,
    _read_basin_file,
    _safe_mean,
    _threshold_rows,
)
from build_prediction_cache import DEFAULT_BASIN_FILE, DEFAULT_CACHE_DIR
from neuralhydrology.utils.config import Config
from perturbation_utils import identify_high_flow_events


DEFAULT_OUTPUT_DIR = Path("experiments/results/rating_curve_uncertainty/full_eval_cached")
DETERMINISTIC_SCENARIOS = ["original", "tail_flatten_20", "tail_amplify_20", "tail_amplify_50"]
STOCHASTIC_SCENARIOS = ["tail_stochastic_moderate", "tail_stochastic_strong"]
RANKING_METRICS = {
    "mean_pinball": "lower",
    "q50_nse": "higher",
    "q50_kge": "higher",
    "q50_mae": "lower",
    "q95_upper_miss_rate": "lower",
}
EVENT_RANKING_METRICS = {
    "event_pinball_q095_mean": "lower",
}


@dataclass
class TargetCache:
    period: str
    scenario: str
    realization: int
    target: np.ndarray
    basin_id: np.ndarray
    date: np.ndarray
    perturbation_rows: list[dict[str, Any]]
    example_rows: list[dict[str, Any]]
    event_positions_flat: np.ndarray
    event_offsets: np.ndarray
    event_lengths: np.ndarray
    event_ids: np.ndarray
    event_basin_ids: np.ndarray
    event_threshold_values: np.ndarray
    event_start_dates: np.ndarray
    event_end_dates: np.ndarray
    event_durations: np.ndarray
    event_peak_positions: np.ndarray
    event_observed_peak_dates: np.ndarray


def _quantile_column(quantile: float) -> str:
    return f"q{quantile:.2f}".replace(".", "")


def _read_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def _coerce_seed(value: Any) -> int | str:
    try:
        return int(value)
    except (TypeError, ValueError):
        return str(value)


def _seed_sort_value(value: Any) -> tuple[int, int | str]:
    try:
        return 0, int(value)
    except (TypeError, ValueError):
        return 1, str(value)


def _first_config_path(value: Any) -> Path:
    paths = [part.strip() for part in str(value).split(";") if part.strip()]
    if not paths:
        raise ValueError("Missing config_path in cache registry row")
    return Path(paths[0])


def _metadata_path(row: dict[str, Any]) -> Path:
    metadata_file = row.get("metadata_file")
    if metadata_file:
        path = Path(str(metadata_file))
    else:
        path = Path(str(row["cache_file"])).with_suffix(".json")
    if not path.exists():
        raise FileNotFoundError(
            f"Missing cache metadata for {row.get('model_name')} seed{row.get('seed')}: {path}. "
            "Add metadata_file to the cache registry or place a sibling JSON next to cache_file."
        )
    return path


def _write_csv_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                columns.append(key)
                seen.add(key)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    os.replace(tmp, path)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_npz_atomic(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as fp:
        np.savez_compressed(fp, **arrays)
    os.replace(tmp, path)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _target_cache_root(output_dir: Path) -> Path:
    return output_dir / "target_cache"


def _target_cache_stem(period: str, scenario: str, realization: int) -> str:
    return f"{period}__{scenario}__r{realization:03d}"


def _target_cache_paths(output_dir: Path, period: str, scenario: str, realization: int) -> tuple[Path, Path]:
    root = _target_cache_root(output_dir)
    stem = _target_cache_stem(period, scenario, realization)
    return root / f"{stem}.npz", root / f"{stem}.json"


def _target_cache_exists(output_dir: Path, period: str, scenario: str, realization: int) -> bool:
    npz_path, json_path = _target_cache_paths(output_dir, period, scenario, realization)
    return npz_path.exists() and json_path.exists()


def _read_cache_registry(cache_dir: Path) -> list[dict[str, Any]]:
    registry = cache_dir / "cache_registry.csv"
    if not registry.exists():
        raise FileNotFoundError(f"Missing cache registry: {registry}")
    rows = _read_csv_rows(registry)
    for row in rows:
        row["seed"] = _coerce_seed(row["seed"])
        row["sample_count"] = int(row["sample_count"])
        row["basin_count"] = int(row["basin_count"])
    return rows


def _model_selected(row: dict[str, Any], models: list[str]) -> bool:
    if "all" in models:
        return True
    model_name = str(row["model_name"])
    run_label = f"{model_name}_seed{row['seed']}"
    return model_name in models or run_label in models


def _load_cached_run(row: dict[str, Any]) -> RunData:
    with _metadata_path(row).open("r", encoding="utf-8") as fp:
        metadata = json.load(fp)
    arrays = np.load(row["cache_file"])
    quantiles = [float(q) for q in metadata["quantiles"]]
    y_hat_columns = []
    if metadata["model_family"] == "deterministic":
        y_hat_columns.append(np.asarray(arrays["qsim_mm_d"], dtype=np.float64))
    else:
        for quantile in quantiles:
            y_hat_columns.append(np.asarray(arrays[_quantile_column(quantile)], dtype=np.float64))
    y_hat = np.stack(y_hat_columns, axis=1)
    return RunData(
        run_dir=Path(str(metadata.get("run_dir") or row.get("source_dir") or Path(str(row["cache_file"])).parent)),
        source="prediction_cache",
        model=str(metadata["model_name"]),
        seed=_coerce_seed(metadata["seed"]),
        period=str(metadata["period"]),
        target_variable=str(metadata["target_variable"]),
        quantiles=quantiles,
        y_hat=y_hat,
        observed=np.asarray(arrays["observed_q_mm_d"], dtype=np.float64),
        basin_id=np.asarray([str(value) for value in arrays["basin_id"]], dtype=object),
        date=np.asarray([str(value) for value in arrays["date"]], dtype=object),
        checkpoint=str(metadata.get("checkpoint", "")),
    )


def _selected_scenarios(args: argparse.Namespace) -> list[tuple[str, dict[str, Any], list[int]]]:
    config = _load_scenario_config(args.scenario_file)
    scenario_names = args.scenarios or DETERMINISTIC_SCENARIOS
    selected = []
    for name in scenario_names:
        if name not in config["scenarios"]:
            raise ValueError(f"Unknown scenario {name}")
        scenario = dict(config["scenarios"][name])
        if scenario.get("kind") == "stochastic":
            start = int(args.realization_start)
            stop = args.realization_stop if args.realization_stop is not None else args.stochastic_realizations
            realizations = list(range(start, int(stop) + 1))
        else:
            realizations = [0]
        selected.append((name, scenario, realizations))
    return selected


def _job_key(row: dict[str, Any], scenario: str, realization: int) -> str:
    return f"{row['period']}|{scenario}|{realization}|{row['model_name']}|{row['seed']}"


def _job_dir(output_dir: Path, row: dict[str, Any], scenario: str, realization: int) -> Path:
    return (output_dir / "jobs" / str(row["period"]) / scenario / f"r{realization:03d}" /
            f"{row['model_name']}_seed{row['seed']}")


def _status_path(output_dir: Path, row: dict[str, Any], scenario: str, realization: int) -> Path:
    return _job_dir(output_dir, row, scenario, realization) / "job_status.json"


def _is_completed(output_dir: Path, row: dict[str, Any], scenario: str, realization: int) -> bool:
    status = _status_path(output_dir, row, scenario, realization)
    if not status.exists():
        return False
    with status.open("r", encoding="utf-8") as fp:
        payload = json.load(fp)
    return payload.get("status") == "completed"


def _job_registry_update(output_dir: Path, payload: dict[str, Any]) -> None:
    path = output_dir / "job_registry.csv"
    rows = _read_csv_rows(path)
    key = payload["job_key"]
    rows = [row for row in rows if row.get("job_key") != key]
    rows.append(payload)
    rows.sort(key=lambda row: row["job_key"])
    _write_csv_atomic(path, rows)


def _config_path_available(row: dict[str, Any]) -> bool:
    return bool(str(row.get("config_path", "")).strip())


def _resolve_threshold_source(period_rows: list[dict[str, Any]], requested: str | None) -> str:
    if requested is not None:
        return requested
    if period_rows and _config_path_available(period_rows[0]):
        return "config_train"
    return "cache_observed_period"


def _threshold_rows_from_cache_observed(
    thresholds: dict[str, dict[str, float]],
    period: str,
    note: str,
) -> list[dict[str, Any]]:
    rows = []
    for basin, values in sorted(thresholds.items()):
        row = {
            "period": period,
            "basin_id": basin,
            "threshold_source": "cache_observed_period",
            "threshold_period": period,
            "train_start_date": "",
            "train_end_date": "",
            "note": note,
        }
        row.update(values)
        rows.append(row)
    return rows


def _observed_by_basin_from_cache(run: RunData, basins: list[str] | None) -> dict[str, np.ndarray]:
    selected = set(str(basin) for basin in basins) if basins is not None else set(run.basin_id.astype(str))
    observed_by_basin: dict[str, np.ndarray] = {}
    basin_ids = run.basin_id.astype(str)
    for basin in sorted(selected):
        values = run.observed[basin_ids == basin]
        if values.size:
            observed_by_basin[basin] = values[np.isfinite(values)]
    return observed_by_basin


def _compute_thresholds(
    output_dir: Path,
    cache_rows: list[dict[str, Any]],
    basin_file: Path | None,
    threshold_source: str | None,
) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, dict[str, str]]]:
    thresholds_by_period: dict[str, dict[str, dict[str, float]]] = {}
    threshold_metadata_by_period: dict[str, dict[str, str]] = {}
    threshold_rows: list[dict[str, Any]] = []
    for period in sorted({str(row["period"]) for row in cache_rows}):
        period_rows = [row for row in cache_rows if str(row["period"]) == period]
        source = _resolve_threshold_source(period_rows, threshold_source)
        note = ""
        if basin_file is not None:
            basins = _read_basin_file(basin_file)
        else:
            run = _load_cached_run(period_rows[0])
            basins = sorted(set(run.basin_id.astype(str)))
        from perturbation_utils import compute_basin_thresholds

        if source == "config_train":
            if not _config_path_available(period_rows[0]):
                raise ValueError(
                    f"Cannot compute config_train thresholds for period={period}: cache registry row has no "
                    "config_path. Use --threshold-source cache_observed_period for external deterministic caches."
                )
            config_path = _first_config_path(period_rows[0]["config_path"])
            if not config_path.exists():
                raise FileNotFoundError(
                    f"Cannot compute config_train thresholds for period={period}: config_path does not exist: "
                    f"{config_path}. Use --threshold-source cache_observed_period only if cached-period "
                    "observations are scientifically appropriate for this evaluation."
                )
            cfg = Config(config_path)
            train_observed = _load_training_observations(cfg, basins)
            thresholds = compute_basin_thresholds(train_observed)
            threshold_rows.extend(_threshold_rows(thresholds, period, cfg))
            note = "Thresholds computed from NeuralHydrology training observations using config_path."
            threshold_period = "train"
        elif source == "cache_observed_period":
            run = _load_cached_run(_canonical_cache_row(cache_rows, period))
            observed_by_basin = _observed_by_basin_from_cache(run, basins)
            if not observed_by_basin:
                raise ValueError(
                    f"Cannot compute cache_observed_period thresholds for period={period}: no finite cached "
                    "observed_q_mm_d values were available."
                )
            thresholds = compute_basin_thresholds(observed_by_basin)
            note = (
                "Thresholds computed from cached period observations because no NeuralHydrology config_path "
                "was available."
            )
            threshold_rows.extend(_threshold_rows_from_cache_observed(thresholds, period, note))
            threshold_period = period
        else:
            raise ValueError(f"Unsupported threshold source: {source}")
        thresholds_by_period[period] = thresholds
        threshold_metadata_by_period[period] = {
            "threshold_source": source,
            "threshold_period": threshold_period,
            "threshold_note": note,
        }
    _write_csv_atomic(output_dir / "training_thresholds.csv", threshold_rows)
    return thresholds_by_period, threshold_metadata_by_period


def _canonical_cache_row(cache_rows: list[dict[str, Any]], period: str) -> dict[str, Any]:
    period_rows = [row for row in cache_rows if str(row["period"]) == str(period)]
    if not period_rows:
        raise ValueError(f"No prediction cache rows available for period={period}")

    def sort_key(row: dict[str, Any]) -> tuple[int, int, str, tuple[int, int | str]]:
        model_name = str(row["model_name"])
        family = str(row.get("model_family", ""))
        return (
            0 if family == "deterministic" else 1,
            0 if model_name in {"standard_cudalstm", "standard_cudalstm_ensemble"} else 1,
            model_name,
            _seed_sort_value(row["seed"]),
        )

    return sorted(period_rows, key=sort_key)[0]


def _event_cache_arrays(run: RunData, target: np.ndarray, scenario: str, realization: int) -> dict[str, np.ndarray]:
    basin_ids = run.basin_id.astype(str)
    valid_all = np.isfinite(target) & np.isfinite(run.observed) & np.all(np.isfinite(run.y_hat), axis=1)
    positions_flat: list[int] = []
    offsets: list[int] = []
    lengths: list[int] = []
    event_ids: list[str] = []
    event_basin_ids: list[str] = []
    threshold_values: list[float] = []
    start_dates: list[str] = []
    end_dates: list[str] = []
    durations: list[int] = []
    peak_positions: list[int] = []
    observed_peak_dates: list[str] = []

    for basin in sorted({str(value) for value in basin_ids}):
        basin_positions = np.where(valid_all & (basin_ids == basin))[0]
        if basin_positions.size == 0:
            continue
        basin_reference = run.observed[basin_positions]
        finite_reference = basin_reference[np.isfinite(basin_reference)]
        if finite_reference.size == 0:
            continue
        threshold = float(np.percentile(finite_reference, 99.0))
        events = identify_high_flow_events(basin_reference, threshold, min_event_gap=1, min_event_length=1)
        for event_number, local_positions in enumerate(events, start=1):
            positions = basin_positions[local_positions]
            if positions.size == 0:
                continue
            reference_event = run.observed[positions]
            peak_position = int(positions[int(np.argmax(reference_event))])
            offsets.append(len(positions_flat))
            lengths.append(int(positions.size))
            positions_flat.extend(int(position) for position in positions)
            event_ids.append(f"{run.period}_basin_p99_{basin}_{event_number:03d}")
            event_basin_ids.append(basin)
            threshold_values.append(threshold)
            start_dates.append(str(pd.Timestamp(run.date[positions[0]]).date()))
            end_dates.append(str(pd.Timestamp(run.date[positions[-1]]).date()))
            durations.append(int(positions.size))
            peak_positions.append(peak_position)
            observed_peak_dates.append(str(pd.Timestamp(run.date[peak_position]).date()))

    return {
        "event_positions_flat": np.asarray(positions_flat, dtype=np.int64),
        "event_offsets": np.asarray(offsets, dtype=np.int64),
        "event_lengths": np.asarray(lengths, dtype=np.int64),
        "event_ids": np.asarray(event_ids, dtype="<U96"),
        "event_basin_ids": np.asarray(event_basin_ids, dtype="<U16"),
        "event_threshold_values": np.asarray(threshold_values, dtype=np.float64),
        "event_start_dates": np.asarray(start_dates, dtype="<U16"),
        "event_end_dates": np.asarray(end_dates, dtype="<U16"),
        "event_durations": np.asarray(durations, dtype=np.int64),
        "event_peak_positions": np.asarray(peak_positions, dtype=np.int64),
        "event_observed_peak_dates": np.asarray(observed_peak_dates, dtype="<U16"),
    }


def _build_target_cache(canonical_row: dict[str, Any],
                        scenario_name: str,
                        scenario: dict[str, Any],
                        realization: int,
                        thresholds: dict[str, dict[str, float]],
                        threshold_metadata: dict[str, str],
                        output_dir: Path,
                        overwrite: bool) -> None:
    period = str(canonical_row["period"])
    npz_path, json_path = _target_cache_paths(output_dir, period, scenario_name, realization)
    if npz_path.exists() and json_path.exists() and not overwrite:
        print(f"target cache exists, skipping: {npz_path}", flush=True)
        return

    started = perf_counter()
    run = _load_cached_run(canonical_row)
    example_basins = set(sorted(set(run.basin_id.astype(str)))[:5])
    target, perturbation_rows, example_rows = _apply_scenario(
        run, thresholds, scenario_name, scenario, realization, example_basins
    )
    event_arrays = _event_cache_arrays(run, target, scenario_name, realization)
    build_seconds = perf_counter() - started

    write_started = perf_counter()
    arrays = {
        "target_q_mm_d": np.asarray(target, dtype=np.float64),
        "observed_q_mm_d": np.asarray(run.observed, dtype=np.float64),
        "basin_id": np.asarray([str(value) for value in run.basin_id], dtype="<U16"),
        "date": np.asarray([str(value) for value in run.date], dtype="<U16"),
        **event_arrays,
    }
    _write_npz_atomic(npz_path, arrays)
    metadata = {
        "period": period,
        "scenario": scenario_name,
        "realization": int(realization),
        "realization_id": int(realization),
        "kind": str(scenario.get("kind", "original")),
        "canonical_model_name": canonical_row["model_name"],
        "canonical_seed": _json_safe(canonical_row["seed"]),
        "canonical_cache_file": canonical_row["cache_file"],
        "sample_count": int(run.observed.size),
        "basin_count": int(len(set(run.basin_id.astype(str)))),
        "event_count": int(event_arrays["event_lengths"].size),
        "target_cache_file": str(npz_path),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "target_cache_build_seconds": build_seconds,
        "threshold_source": threshold_metadata.get("threshold_source", ""),
        "threshold_period": threshold_metadata.get("threshold_period", ""),
        "threshold_note": threshold_metadata.get("threshold_note", ""),
        "perturbation_rows": _json_safe(perturbation_rows),
        "example_rows": _json_safe(example_rows),
    }
    _write_json_atomic(json_path, metadata)
    write_seconds = perf_counter() - write_started
    print(
        f"built target cache: {period}|{scenario_name}|r{realization} "
        f"build_seconds={build_seconds:.3f} write_seconds={write_seconds:.3f} path={npz_path}",
        flush=True,
    )


def _load_target_cache(output_dir: Path, period: str, scenario: str, realization: int) -> TargetCache:
    npz_path, json_path = _target_cache_paths(output_dir, period, scenario, realization)
    if not npz_path.exists() or not json_path.exists():
        raise FileNotFoundError(f"Missing target cache for {period}|{scenario}|r{realization}: {npz_path}")
    with json_path.open("r", encoding="utf-8") as fp:
        metadata = json.load(fp)
    arrays = np.load(npz_path)
    return TargetCache(
        period=str(metadata["period"]),
        scenario=str(metadata["scenario"]),
        realization=int(metadata["realization"]),
        target=np.asarray(arrays["target_q_mm_d"], dtype=np.float64),
        basin_id=np.asarray([str(value) for value in arrays["basin_id"]], dtype=object),
        date=np.asarray([str(value) for value in arrays["date"]], dtype=object),
        perturbation_rows=list(metadata.get("perturbation_rows", [])),
        example_rows=list(metadata.get("example_rows", [])),
        event_positions_flat=np.asarray(arrays["event_positions_flat"], dtype=np.int64),
        event_offsets=np.asarray(arrays["event_offsets"], dtype=np.int64),
        event_lengths=np.asarray(arrays["event_lengths"], dtype=np.int64),
        event_ids=np.asarray([str(value) for value in arrays["event_ids"]], dtype=object),
        event_basin_ids=np.asarray([str(value) for value in arrays["event_basin_ids"]], dtype=object),
        event_threshold_values=np.asarray(arrays["event_threshold_values"], dtype=np.float64),
        event_start_dates=np.asarray([str(value) for value in arrays["event_start_dates"]], dtype=object),
        event_end_dates=np.asarray([str(value) for value in arrays["event_end_dates"]], dtype=object),
        event_durations=np.asarray(arrays["event_durations"], dtype=np.int64),
        event_peak_positions=np.asarray(arrays["event_peak_positions"], dtype=np.int64),
        event_observed_peak_dates=np.asarray([str(value) for value in arrays["event_observed_peak_dates"]], dtype=object),
    )


def _assert_target_cache_compatible(run: RunData, target_cache: TargetCache) -> None:
    if run.observed.shape[0] != target_cache.target.shape[0]:
        raise ValueError(
            f"Target cache sample count mismatch for {run.run_label}: "
            f"{target_cache.target.shape[0]} target samples vs {run.observed.shape[0]} predictions"
        )
    if str(run.period) != target_cache.period:
        raise ValueError(f"Target cache period mismatch for {run.run_label}: {target_cache.period} vs {run.period}")
    if run.basin_id.size:
        check_indices = np.unique(np.asarray([0, run.basin_id.size // 2, run.basin_id.size - 1], dtype=np.int64))
        for idx in check_indices:
            if str(run.basin_id[idx]) != str(target_cache.basin_id[idx]) or str(run.date[idx]) != str(target_cache.date[idx]):
                raise ValueError(
                    f"Target cache sample axis mismatch for {run.run_label} at index {idx}: "
                    f"{run.basin_id[idx]} {run.date[idx]} vs {target_cache.basin_id[idx]} {target_cache.date[idx]}"
                )


def _event_metrics_from_target_cache(run: RunData, target_cache: TargetCache) -> list[dict[str, Any]]:
    rows = []
    target = target_cache.target
    q05_idx = _get_quantile_index(run.quantiles, 0.05)
    q10_idx = _get_quantile_index(run.quantiles, 0.10)
    q50_idx = _get_quantile_index(run.quantiles, 0.50)
    q90_idx = _get_quantile_index(run.quantiles, 0.90)
    q95_idx = _get_quantile_index(run.quantiles, 0.95)
    if q50_idx is None:
        q50_idx = 0

    for idx in range(target_cache.event_lengths.size):
        offset = int(target_cache.event_offsets[idx])
        length = int(target_cache.event_lengths[idx])
        positions = target_cache.event_positions_flat[offset:offset + length]
        if positions.size == 0:
            continue
        peak_position = int(target_cache.event_peak_positions[idx])
        event_target = target[positions]
        event_y_hat = run.y_hat[positions]
        y_hat_peak = run.y_hat[peak_position]
        observed_peak = float(target[peak_position])
        losses = _pinball(event_y_hat, event_target, run.quantiles)
        row = {
            **_metric_context(run, target_cache.scenario, target_cache.realization),
            "event_id": str(target_cache.event_ids[idx]),
            "basin_id": str(target_cache.event_basin_ids[idx]),
            "threshold_type": "basin_p99",
            "threshold_value": float(target_cache.event_threshold_values[idx]),
            "event_start_date": str(target_cache.event_start_dates[idx]),
            "event_end_date": str(target_cache.event_end_dates[idx]),
            "duration": int(target_cache.event_durations[idx]),
            "observed_peak": observed_peak,
            "observed_peak_date": str(target_cache.event_observed_peak_dates[idx]),
            "q50_abs_error_at_peak": float(abs(y_hat_peak[q50_idx] - observed_peak)),
            "q50_signed_error_at_peak": float(y_hat_peak[q50_idx] - observed_peak),
            "q05_q95_coverage": _coverage(event_y_hat, event_target, q05_idx, q95_idx),
            "q10_q90_coverage": _coverage(event_y_hat, event_target, q10_idx, q90_idx),
            "q95_upper_miss": float(observed_peak > y_hat_peak[q95_idx]) if q95_idx is not None else math.nan,
            "q90_upper_miss": float(observed_peak > y_hat_peak[q90_idx]) if q90_idx is not None else math.nan,
            "q05_q95_width_at_peak": (
                float(y_hat_peak[q95_idx] - y_hat_peak[q05_idx])
                if q05_idx is not None and q95_idx is not None
                else math.nan
            ),
        }
        for quantile_idx, quantile in enumerate(run.quantiles):
            label = _quantile_label(quantile)
            row[f"event_pinball_{label}"] = _safe_mean(losses[:, quantile_idx])
            row[f"peak_pinball_{label}"] = float(
                _pinball(
                    y_hat_peak[quantile_idx:quantile_idx + 1].reshape(1, 1),
                    np.asarray([observed_peak]),
                    [quantile],
                )[0, 0]
            )
            row[f"qhat_{label}_at_peak"] = float(y_hat_peak[quantile_idx])
        rows.append(row)
    return rows


def _run_job(row: dict[str, Any],
             scenario_name: str,
             scenario: dict[str, Any],
             realization: int,
             thresholds: dict[str, dict[str, float]],
             output_dir: Path,
             overwrite: bool,
             skip_completed: bool) -> None:
    if skip_completed and not overwrite and _is_completed(output_dir, row, scenario_name, realization):
        print(f"skip completed job: {_job_key(row, scenario_name, realization)}", flush=True)
        return
    job_dir = _job_dir(output_dir, row, scenario_name, realization)
    job_dir.mkdir(parents=True, exist_ok=True)
    key = _job_key(row, scenario_name, realization)
    started = datetime.now().isoformat(timespec="seconds")
    try:
        run = _load_cached_run(row)
        example_basins = set(sorted(set(run.basin_id.astype(str)))[:5])
        target, perturbation_rows, example_rows = _apply_scenario(
            run, thresholds, scenario_name, scenario, realization, example_basins
        )
        per_basin_rows = _per_basin_metrics(run, target, scenario_name, realization)
        summary_row, reliability_rows = _overall_metrics(run, target, per_basin_rows, scenario_name, realization)
        event_rows = _event_metrics(run, target, scenario_name, realization)
        event_summary_rows = _event_summary(event_rows)

        _write_csv_atomic(job_dir / "scenario_metric_summary.csv", [summary_row])
        _write_csv_atomic(job_dir / "per_basin_metric_sensitivity.csv", per_basin_rows)
        _write_csv_atomic(job_dir / "event_metric_sensitivity.csv", event_rows)
        _write_csv_atomic(job_dir / "event_summary.csv", event_summary_rows)
        _write_csv_atomic(job_dir / "reliability.csv", reliability_rows)
        _write_csv_atomic(job_dir / "perturbation_audit_full.csv", perturbation_rows)
        _write_csv_atomic(job_dir / "hydrograph_examples.csv", example_rows)
        status = {
            "job_key": key,
            "status": "completed",
            "period": row["period"],
            "scenario": scenario_name,
            "realization_id": realization,
            "model_name": row["model_name"],
            "seed": row["seed"],
            "started_at": started,
            "finished_at": datetime.now().isoformat(timespec="seconds"),
            "job_dir": str(job_dir),
        }
        _write_json_atomic(job_dir / "job_status.json", status)
        _job_registry_update(output_dir, status)
        print(f"completed job: {key}", flush=True)
    except Exception as exc:
        status = {
            "job_key": key,
            "status": "failed",
            "period": row["period"],
            "scenario": scenario_name,
            "realization_id": realization,
            "model_name": row["model_name"],
            "seed": row["seed"],
            "started_at": started,
            "finished_at": datetime.now().isoformat(timespec="seconds"),
            "job_dir": str(job_dir),
            "error": repr(exc),
            "traceback": traceback.format_exc(),
        }
        _write_json_atomic(job_dir / "job_status.json", status)
        _job_registry_update(output_dir, status)
        print(f"failed job: {key}: {exc}", flush=True)


def _run_job_from_target_cache(row: dict[str, Any],
                               target_cache: TargetCache,
                               output_dir: Path,
                               overwrite: bool,
                               skip_completed: bool) -> None:
    scenario_name = target_cache.scenario
    realization = target_cache.realization
    if skip_completed and not overwrite and _is_completed(output_dir, row, scenario_name, realization):
        print(f"skip completed job: {_job_key(row, scenario_name, realization)}", flush=True)
        return

    job_dir = _job_dir(output_dir, row, scenario_name, realization)
    job_dir.mkdir(parents=True, exist_ok=True)
    key = _job_key(row, scenario_name, realization)
    started = datetime.now().isoformat(timespec="seconds")
    score_seconds = math.nan
    write_seconds = math.nan
    total_started = perf_counter()
    try:
        score_started = perf_counter()
        run = _load_cached_run(row)
        _assert_target_cache_compatible(run, target_cache)
        per_basin_rows = _per_basin_metrics(run, target_cache.target, scenario_name, realization)
        summary_row, reliability_rows = _overall_metrics(run, target_cache.target, per_basin_rows, scenario_name, realization)
        event_rows = _event_metrics_from_target_cache(run, target_cache)
        event_summary_rows = _event_summary(event_rows)
        score_seconds = perf_counter() - score_started

        write_started = perf_counter()
        _write_csv_atomic(job_dir / "scenario_metric_summary.csv", [summary_row])
        _write_csv_atomic(job_dir / "per_basin_metric_sensitivity.csv", per_basin_rows)
        _write_csv_atomic(job_dir / "event_metric_sensitivity.csv", event_rows)
        _write_csv_atomic(job_dir / "event_summary.csv", event_summary_rows)
        _write_csv_atomic(job_dir / "reliability.csv", reliability_rows)
        _write_csv_atomic(job_dir / "perturbation_audit_full.csv", target_cache.perturbation_rows)
        _write_csv_atomic(job_dir / "hydrograph_examples.csv", target_cache.example_rows)
        write_seconds = perf_counter() - write_started
        status = {
            "job_key": key,
            "status": "completed",
            "period": row["period"],
            "scenario": scenario_name,
            "realization_id": realization,
            "model_name": row["model_name"],
            "seed": row["seed"],
            "started_at": started,
            "finished_at": datetime.now().isoformat(timespec="seconds"),
            "job_dir": str(job_dir),
            "score_from_target_cache": True,
            "model_scoring_seconds": score_seconds,
            "write_seconds": write_seconds,
            "total_seconds": perf_counter() - total_started,
        }
        _write_json_atomic(job_dir / "job_status.json", status)
        _job_registry_update(output_dir, status)
        print(
            f"completed job: {key} "
            f"model_scoring_seconds={score_seconds:.3f} write_seconds={write_seconds:.3f}",
            flush=True,
        )
    except Exception as exc:
        status = {
            "job_key": key,
            "status": "failed",
            "period": row["period"],
            "scenario": scenario_name,
            "realization_id": realization,
            "model_name": row["model_name"],
            "seed": row["seed"],
            "started_at": started,
            "finished_at": datetime.now().isoformat(timespec="seconds"),
            "job_dir": str(job_dir),
            "score_from_target_cache": True,
            "model_scoring_seconds": score_seconds,
            "write_seconds": write_seconds,
            "total_seconds": perf_counter() - total_started,
            "error": repr(exc),
            "traceback": traceback.format_exc(),
        }
        _write_json_atomic(job_dir / "job_status.json", status)
        _job_registry_update(output_dir, status)
        print(f"failed job: {key}: {exc}", flush=True)


def _concat_job_csv(output_dir: Path, filename: str) -> pd.DataFrame:
    frames = []
    for path in sorted((output_dir / "jobs").glob(f"*/*/*/*/{filename}")):
        frames.append(pd.read_csv(path, dtype={"basin_id": str}))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _write_df(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _with_deltas(df: pd.DataFrame, metrics: list[str], keys: list[str]) -> pd.DataFrame:
    if df.empty or "original" not in set(df.get("scenario", [])):
        return df
    available = [metric for metric in metrics if metric in df.columns]
    original = df[df["scenario"].eq("original")][keys + available].copy()
    original = original.rename(columns={metric: f"{metric}_original" for metric in available})
    merged = df.merge(original, on=keys, how="left")
    for metric in available:
        merged[f"{metric}_delta_from_original"] = (
            pd.to_numeric(merged[metric], errors="coerce")
            - pd.to_numeric(merged[f"{metric}_original"], errors="coerce")
        )
    return merged


def _ranking_sensitivity(summary: pd.DataFrame, event_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add_rankings(df: pd.DataFrame, metrics: dict[str, str], source: str) -> None:
        for period in sorted(df["period"].dropna().unique()):
            period_df = df[df["period"].eq(period)]
            for metric, direction in metrics.items():
                if metric not in period_df:
                    continue
                original = period_df[period_df["scenario"].eq("original")][["run_label", metric]].copy()
                original[metric] = pd.to_numeric(original[metric], errors="coerce")
                original = original[np.isfinite(original[metric])]
                if original.empty:
                    continue
                ascending = direction == "lower"
                original["original_rank"] = original[metric].rank(method="min", ascending=ascending)
                original_best = original.sort_values("original_rank").iloc[0]["run_label"]
                for (scenario, realization), group in period_df[~period_df["scenario"].eq("original")].groupby(
                    ["scenario", "realization"], dropna=False
                ):
                    current = group[["run_label", metric]].copy()
                    current[metric] = pd.to_numeric(current[metric], errors="coerce")
                    current = current[np.isfinite(current[metric])]
                    if current.empty:
                        continue
                    current["perturbed_rank"] = current[metric].rank(method="min", ascending=ascending)
                    merged = current.merge(original[["run_label", "original_rank"]], on="run_label", how="left")
                    merged["rank_delta"] = merged["perturbed_rank"] - merged["original_rank"]
                    perturbed_best = merged.sort_values("perturbed_rank").iloc[0]["run_label"]
                    rows.append({
                        "period": period,
                        "scenario": scenario,
                        "realization": realization,
                        "realization_id": realization,
                        "metric": metric,
                        "source": source,
                        "direction": direction,
                        "original_best": original_best,
                        "perturbed_best": perturbed_best,
                        "best_changed": bool(original_best != perturbed_best),
                        "ranking": ";".join(
                            f"{row.run_label}:{row.perturbed_rank:g}" for row in merged.sort_values("perturbed_rank").itertuples()
                        ),
                        "rank_changes": ";".join(
                            f"{row.run_label}:{row.rank_delta:g}" for row in merged.sort_values("run_label").itertuples()
                        ),
                    })

    if not summary.empty:
        add_rankings(summary, RANKING_METRICS, "scenario_metric_summary")
    if not event_summary.empty:
        add_rankings(event_summary, EVENT_RANKING_METRICS, "event_summary")
    return pd.DataFrame(rows)


def _stochastic_summary(summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return pd.DataFrame()
    metrics = ["mean_pinball", "q50_nse", "q50_mae", "q95_upper_miss_rate"]
    delta_df = _with_deltas(summary, metrics, ["period", "run_label"])
    rows = []
    stochastic = delta_df[delta_df["scenario"].astype(str).str.contains("stochastic", case=False, na=False)]
    for (period, scenario, realization), group in stochastic.groupby(["period", "scenario", "realization"], dropna=False):
        for metric in metrics:
            col = f"{metric}_delta_from_original"
            if col not in group:
                continue
            values = pd.to_numeric(group[col], errors="coerce").to_numpy(dtype=np.float64)
            values = values[np.isfinite(values)]
            if values.size == 0:
                continue
            rows.append({
                "period": period,
                "scenario": scenario,
                "realization_id": realization,
                "seed": "",
                "metric": metric,
                "row_count": int(values.size),
                "mean_metric_shift": float(np.mean(values)),
                "metric_shift_q05": float(np.percentile(values, 5)),
                "metric_shift_q50": float(np.percentile(values, 50)),
                "metric_shift_q95": float(np.percentile(values, 95)),
            })
    return pd.DataFrame(rows)


def aggregate(output_dir: Path) -> None:
    scenario = _concat_job_csv(output_dir, "scenario_metric_summary.csv")
    per_basin = _concat_job_csv(output_dir, "per_basin_metric_sensitivity.csv")
    events = _concat_job_csv(output_dir, "event_metric_sensitivity.csv")
    event_summary = _concat_job_csv(output_dir, "event_summary.csv")
    reliability = _concat_job_csv(output_dir, "reliability.csv")
    perturbation = _concat_job_csv(output_dir, "perturbation_audit_full.csv")
    examples = _concat_job_csv(output_dir, "hydrograph_examples.csv")
    if not perturbation.empty:
        perturbation = perturbation.drop_duplicates(["period", "scenario", "realization", "basin_id"])
    per_basin = _with_deltas(per_basin, [
        "q50_nse", "q50_kge", "q50_mae", "q50_rmse", "q50_bias", "mean_pinball",
        "basin_p99_peak_q50_abs_error", "q95_upper_miss_rate",
    ], ["period", "run_label", "basin_id"])
    events = _with_deltas(events, [
        "q50_abs_error_at_peak", "event_pinball_q050", "event_pinball_q090", "event_pinball_q095",
        "q05_q95_coverage", "q95_upper_miss", "q05_q95_width_at_peak",
    ], ["period", "run_label", "event_id"])
    ranking = _ranking_sensitivity(scenario, event_summary)
    stochastic = _stochastic_summary(scenario)
    _write_df(output_dir / "scenario_metric_summary.csv", scenario)
    _write_df(output_dir / "metrics_summary.csv", scenario)
    _write_df(output_dir / "per_basin_metric_sensitivity.csv", per_basin)
    _write_df(output_dir / "event_metric_sensitivity.csv", events)
    _write_df(output_dir / "event_summary.csv", event_summary)
    _write_df(output_dir / "reliability.csv", reliability)
    _write_df(output_dir / "perturbation_audit_full.csv", perturbation)
    _write_df(output_dir / "hydrograph_examples.csv", examples)
    _write_df(output_dir / "ranking_sensitivity.csv", ranking)
    _write_df(output_dir / "stochastic_realization_summary.csv", stochastic)
    print(f"aggregated jobs under {output_dir}", flush=True)


def _planned_jobs(cache_rows: list[dict[str, Any]], scenarios: list[tuple[str, dict[str, Any], list[int]]],
                  output_dir: Path) -> list[tuple[dict[str, Any], str, dict[str, Any], int, bool]]:
    jobs = []
    for row in cache_rows:
        for scenario_name, scenario, realizations in scenarios:
            for realization in realizations:
                jobs.append((row, scenario_name, scenario, realization,
                             _is_completed(output_dir, row, scenario_name, realization)))
    return jobs


def _planned_target_caches(cache_rows: list[dict[str, Any]],
                           scenarios: list[tuple[str, dict[str, Any], list[int]]],
                           output_dir: Path) -> list[tuple[dict[str, Any], str, dict[str, Any], int, bool]]:
    plans = []
    for period in sorted({str(row["period"]) for row in cache_rows}):
        canonical_row = _canonical_cache_row(cache_rows, period)
        for scenario_name, scenario, realizations in scenarios:
            for realization in realizations:
                plans.append((
                    canonical_row,
                    scenario_name,
                    scenario,
                    realization,
                    _target_cache_exists(output_dir, period, scenario_name, realization),
                ))
    return plans


def _build_target_caches(plans: list[tuple[dict[str, Any], str, dict[str, Any], int, bool]],
                         thresholds_by_period: dict[str, dict[str, dict[str, float]]],
                         threshold_metadata_by_period: dict[str, dict[str, str]],
                         output_dir: Path,
                         overwrite: bool) -> None:
    for canonical_row, scenario_name, scenario, realization, exists in plans:
        if exists and not overwrite:
            print(
                f"target cache exists, skipping: {canonical_row['period']}|{scenario_name}|r{realization}",
                flush=True,
            )
            continue
        _build_target_cache(
            canonical_row,
            scenario_name,
            scenario,
            realization,
            thresholds_by_period[str(canonical_row["period"])],
            threshold_metadata_by_period[str(canonical_row["period"])],
            output_dir,
            overwrite,
        )


def _score_jobs_from_target_cache(jobs: list[tuple[dict[str, Any], str, dict[str, Any], int, bool]],
                                  output_dir: Path,
                                  overwrite: bool,
                                  skip_completed: bool) -> None:
    grouped: dict[tuple[str, str, int], list[tuple[dict[str, Any], str, dict[str, Any], int, bool]]] = {}
    for job in jobs:
        row, scenario_name, _, realization, _ = job
        grouped.setdefault((str(row["period"]), scenario_name, realization), []).append(job)

    for (period, scenario_name, realization), group in sorted(grouped.items()):
        load_started = perf_counter()
        target_cache = _load_target_cache(output_dir, period, scenario_name, realization)
        print(
            f"loaded target cache: {period}|{scenario_name}|r{realization} "
            f"load_seconds={perf_counter() - load_started:.3f} model_jobs={len(group)}",
            flush=True,
        )
        for row, _, _, _, _ in group:
            _run_job_from_target_cache(row, target_cache, output_dir, overwrite, skip_completed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--basin-file", type=Path, default=DEFAULT_BASIN_FILE)
    parser.add_argument("--periods", nargs="+", default=["validation", "test"])
    parser.add_argument("--scenario-file", type=Path, default=DEFAULT_SCENARIO_FILE)
    parser.add_argument("--scenarios", nargs="*", default=DETERMINISTIC_SCENARIOS)
    parser.add_argument("--stochastic-realizations", type=int, default=5)
    parser.add_argument("--realization-start", type=int, default=1)
    parser.add_argument("--realization-stop", type=int, default=None)
    parser.add_argument("--models", nargs="+", default=["all"])
    parser.add_argument("--skip-completed", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--only-missing", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--build-target-cache-only", action="store_true")
    parser.add_argument("--score-from-target-cache", action="store_true")
    parser.add_argument("--overwrite-target-cache", action="store_true")
    parser.add_argument("--threshold-source", choices=["config_train", "cache_observed_period"], default=None)
    parser.add_argument("--max-jobs", type=int, default=None)
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--list-missing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.aggregate_only:
        aggregate(args.output_dir)
        return

    cache_rows = [
        row for row in _read_cache_registry(args.cache_dir)
        if str(row["period"]) in set(args.periods) and _model_selected(row, args.models)
    ]
    scenarios = _selected_scenarios(args)
    jobs = _planned_jobs(cache_rows, scenarios, args.output_dir)
    missing = [job for job in jobs if not job[4]]
    target_plans = _planned_target_caches(cache_rows, scenarios, args.output_dir)
    missing_targets = [plan for plan in target_plans if not plan[4]]
    if args.list_missing or args.dry_run:
        print(f"planned_jobs={len(jobs)} completed={len(jobs) - len(missing)} missing={len(missing)}")
        print(
            f"planned_target_caches={len(target_plans)} "
            f"completed_target_caches={len(target_plans) - len(missing_targets)} "
            f"missing_target_caches={len(missing_targets)}"
        )
        for row, scenario_name, _, realization, _ in missing_targets[:100]:
            print(f"missing target-cache {row['period']} {scenario_name} r{realization}")
        if len(missing_targets) > 100:
            print(f"... {len(missing_targets) - 100} more missing target caches")
        for row, scenario_name, _, realization, completed in missing[:200]:
            print(f"missing {row['period']} {scenario_name} r{realization} {row['model_name']} seed{row['seed']}")
        if len(missing) > 200:
            print(f"... {len(missing) - 200} more missing jobs")
        if args.list_missing or args.dry_run:
            return

    if missing_targets or args.overwrite_target_cache:
        thresholds_by_period, threshold_metadata_by_period = _compute_thresholds(
            args.output_dir,
            cache_rows,
            args.basin_file,
            args.threshold_source,
        )
        _build_target_caches(
            target_plans,
            thresholds_by_period,
            threshold_metadata_by_period,
            args.output_dir,
            args.overwrite_target_cache,
        )
    else:
        print("all requested target caches exist; skipping threshold computation", flush=True)
    if args.build_target_cache_only:
        return

    if args.only_missing:
        args.skip_completed = True
    runnable = missing if args.skip_completed and not args.overwrite else jobs
    if args.max_jobs is not None:
        runnable = runnable[:args.max_jobs]
    _score_jobs_from_target_cache(runnable, args.output_dir, args.overwrite, args.skip_completed)
    aggregate(args.output_dir)


if __name__ == "__main__":
    main()
