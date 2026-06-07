from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from build_prediction_cache import DEFAULT_CACHE_DIR, _read_registry, _write_json_atomic, _write_npz_atomic, _write_registry


ENSEMBLE_DEFINITIONS = {
    "standard_cudalstm": {
        "ensemble_name": "standard_cudalstm_ensemble",
        "family": "deterministic",
        "quantiles": [0.5],
    },
    "classicallstm": {
        "ensemble_name": "classicallstm_ensemble",
        "family": "quantile",
        "quantiles": [0.05, 0.10, 0.50, 0.90, 0.95],
    },
}
DEFAULT_PERIODS = ["validation", "test"]
DEFAULT_SEEDS = [111, 222, 333]


def _quantile_column(quantile: float) -> str:
    return f"q{quantile:.2f}".replace(".", "")


def _seed_sort_value(value: Any) -> tuple[int, int | str]:
    try:
        return 0, int(value)
    except (TypeError, ValueError):
        return 1, str(value)


def _read_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def _cache_stem(period: str, ensemble_name: str) -> str:
    return f"{period}__{ensemble_name}__seedensemble"


def _cache_paths(cache_dir: Path, period: str, ensemble_name: str) -> tuple[Path, Path]:
    stem = _cache_stem(period, ensemble_name)
    return cache_dir / f"{stem}.npz", cache_dir / f"{stem}.json"


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as loaded:
        return {name: np.asarray(loaded[name]) for name in loaded.files}


def _load_source(row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    metadata_path = Path(row["metadata_file"])
    with metadata_path.open("r", encoding="utf-8") as fp:
        metadata = json.load(fp)
    return metadata, _load_npz(Path(row["cache_file"]))


def _source_rows(
    registry_rows: list[dict[str, Any]],
    model_name: str,
    period: str,
    seeds: list[int],
) -> list[dict[str, Any]]:
    by_seed = {
        int(row["seed"]): row
        for row in registry_rows
        if row.get("model_name") == model_name
        and row.get("period") == period
        and str(row.get("seed", "")).isdigit()
    }
    missing = [seed for seed in seeds if seed not in by_seed]
    if missing:
        raise FileNotFoundError(f"Missing {model_name} caches for period={period}, seeds={missing}")
    return [by_seed[seed] for seed in seeds]


def _assert_same_array(name: str, left: np.ndarray, right: np.ndarray) -> None:
    if left.shape != right.shape:
        raise ValueError(f"{name} shape mismatch: {left.shape} != {right.shape}")
    if left.dtype.kind in {"f", "c"} or right.dtype.kind in {"f", "c"}:
        if not np.allclose(left, right, equal_nan=True):
            raise ValueError(f"{name} value mismatch")
    elif not np.array_equal(left.astype(str), right.astype(str)):
        raise ValueError(f"{name} value mismatch")


def _assert_mask(name: str, saved: np.ndarray, expected: np.ndarray, source_label: str) -> None:
    if saved.shape != expected.shape or not np.array_equal(saved.astype(bool), expected.astype(bool)):
        raise ValueError(f"{name} mask mismatch in {source_label}")


def _validate_sources(
    source_rows: list[dict[str, Any]],
    loaded: list[tuple[dict[str, Any], dict[str, np.ndarray]]],
    expected_family: str,
    expected_quantiles: list[float],
) -> dict[str, Any]:
    first_metadata, first_arrays = loaded[0]
    observed = np.asarray(first_arrays["observed_q_mm_d"], dtype=np.float64)
    finite_observed = np.isfinite(observed)
    _assert_mask("finite_observed", first_arrays["finite_observed"], finite_observed, str(source_rows[0]["cache_file"]))

    for row, (metadata, arrays) in zip(source_rows, loaded, strict=True):
        label = str(row["cache_file"])
        if metadata["model_family"] != expected_family:
            raise ValueError(f"Unexpected model family for {label}: {metadata['model_family']}")
        quantiles = [float(value) for value in metadata["quantiles"]]
        if len(quantiles) != len(expected_quantiles) or not np.allclose(quantiles, expected_quantiles):
            raise ValueError(f"Unexpected quantiles for {label}: {quantiles}")
        _assert_same_array("basin_id", first_arrays["basin_id"], arrays["basin_id"])
        _assert_same_array("sample_index_within_basin", first_arrays["sample_index_within_basin"], arrays["sample_index_within_basin"])
        _assert_same_array("date", first_arrays["date"], arrays["date"])
        _assert_same_array("observed_q_mm_d", observed, np.asarray(arrays["observed_q_mm_d"], dtype=np.float64))
        _assert_mask("finite_observed", arrays["finite_observed"], np.isfinite(arrays["observed_q_mm_d"]), label)

        if expected_family == "deterministic":
            prediction = np.asarray(arrays["qsim_mm_d"], dtype=np.float64)
            expected_prediction_mask = np.isfinite(prediction)
        else:
            prediction = np.stack(
                [np.asarray(arrays[_quantile_column(quantile)], dtype=np.float64) for quantile in expected_quantiles],
                axis=1,
            )
            expected_prediction_mask = np.all(np.isfinite(prediction), axis=1)
        _assert_mask("finite_prediction", arrays["finite_prediction"], expected_prediction_mask, label)

    return {
        "sample_count": int(observed.size),
        "basin_count": int(len(set(first_arrays["basin_id"].astype(str)))),
        "target_variable": str(first_metadata["target_variable"]),
        "nonfinite_observed_count": int(np.sum(~finite_observed)),
    }


def _common_arrays(first_arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    observed = np.asarray(first_arrays["observed_q_mm_d"], dtype=np.float64)
    return {
        "basin_id": first_arrays["basin_id"].astype(str),
        "sample_index_within_basin": np.asarray(first_arrays["sample_index_within_basin"], dtype=np.int64),
        "date": first_arrays["date"].astype(str),
        "observed_q_mm_d": observed,
        "finite_observed": np.isfinite(observed),
    }


def _build_ensemble(
    cache_dir: Path,
    registry_rows: list[dict[str, Any]],
    model_name: str,
    period: str,
    seeds: list[int],
    overwrite: bool,
    strict_monotonicity: bool,
) -> dict[str, Any]:
    definition = ENSEMBLE_DEFINITIONS[model_name]
    ensemble_name = str(definition["ensemble_name"])
    family = str(definition["family"])
    quantiles = [float(value) for value in definition["quantiles"]]
    npz_path, json_path = _cache_paths(cache_dir, period, ensemble_name)
    if npz_path.exists() and json_path.exists() and not overwrite:
        with json_path.open("r", encoding="utf-8") as fp:
            metadata = json.load(fp)
        print(f"ensemble cache exists, skipping: {npz_path}", flush=True)
        return _registry_row(metadata, npz_path, json_path)

    rows = _source_rows(registry_rows, model_name, period, seeds)
    loaded = [_load_source(row) for row in rows]
    check_summary = _validate_sources(rows, loaded, family, quantiles)
    first_metadata, first_arrays = loaded[0]
    arrays = _common_arrays(first_arrays)

    quantile_violations = 0
    nonfinite_prediction_count = 0
    if family == "deterministic":
        prediction_stack = np.stack(
            [np.asarray(source_arrays["qsim_mm_d"], dtype=np.float64) for _, source_arrays in loaded],
            axis=0,
        )
        qsim = np.mean(prediction_stack, axis=0)
        arrays["qsim_mm_d"] = qsim
        arrays["q050"] = qsim
        arrays["finite_prediction"] = np.all(np.isfinite(prediction_stack), axis=0) & np.isfinite(qsim)
        nonfinite_prediction_count = int(np.sum(~arrays["finite_prediction"]))
    else:
        prediction_stack = np.stack(
            [
                np.stack(
                    [np.asarray(source_arrays[_quantile_column(quantile)], dtype=np.float64) for quantile in quantiles],
                    axis=1,
                )
                for _, source_arrays in loaded
            ],
            axis=0,
        )
        ensemble_prediction = np.mean(prediction_stack, axis=0)
        arrays["finite_prediction"] = np.all(np.isfinite(prediction_stack), axis=(0, 2)) & np.all(
            np.isfinite(ensemble_prediction), axis=1
        )
        nonfinite_prediction_count = int(np.sum(~arrays["finite_prediction"]))
        quantile_violations = int(np.sum(np.diff(ensemble_prediction, axis=1) < -1.0e-9))
        if strict_monotonicity and quantile_violations:
            raise ValueError(f"{ensemble_name} {period} has {quantile_violations} quantile monotonicity violations")
        for idx, quantile in enumerate(quantiles):
            arrays[_quantile_column(quantile)] = ensemble_prediction[:, idx]

    created_at = datetime.now().isoformat(timespec="seconds")
    metadata = {
        "model_name": ensemble_name,
        "model_family": family,
        "seed": "ensemble",
        "period": period,
        "target_variable": check_summary["target_variable"],
        "quantiles": quantiles,
        "run_dir": str(cache_dir),
        "checkpoint": "seedensemble",
        "config_path": ";".join(str(Path(row["config_path"])) for row in rows),
        "config_hash": ";".join(str(row["config_hash"]) for row in rows),
        "sample_count": check_summary["sample_count"],
        "basin_count": check_summary["basin_count"],
        "cache_format": "npz+json",
        "created_at": created_at,
        "source_model_name": model_name,
        "source_seeds": seeds,
        "source_cache_files": [str(row["cache_file"]) for row in rows],
        "source_metadata_files": [str(row["metadata_file"]) for row in rows],
        "source_run_dirs": [str(row["run_dir"]) for row in rows],
        "alignment_checks": {
            "basin_id": "matched",
            "sample_index_within_basin": "matched",
            "date": "matched",
            "observed_q_mm_d": "matched",
            "finite_observed": "matched",
            "finite_prediction": "matched",
        },
        "nonfinite_observed_count": check_summary["nonfinite_observed_count"],
        "nonfinite_prediction_count": nonfinite_prediction_count,
        "quantile_monotonicity_violations": quantile_violations,
    }

    _write_npz_atomic(npz_path, arrays)
    _write_json_atomic(json_path, metadata)
    print(
        f"wrote ensemble cache: {npz_path} "
        f"nonfinite_predictions={nonfinite_prediction_count} quantile_violations={quantile_violations}",
        flush=True,
    )
    return _registry_row(metadata, npz_path, json_path)


def _registry_row(metadata: dict[str, Any], npz_path: Path, json_path: Path) -> dict[str, Any]:
    return {
        "model_name": metadata["model_name"],
        "model_family": metadata["model_family"],
        "seed": metadata["seed"],
        "period": metadata["period"],
        "cache_file": str(npz_path),
        "metadata_file": str(json_path),
        "sample_count": metadata["sample_count"],
        "basin_count": metadata["basin_count"],
        "target_variable": metadata["target_variable"],
        "quantiles": ";".join(str(q) for q in metadata["quantiles"]),
        "run_dir": metadata["run_dir"],
        "config_path": metadata["config_path"],
        "config_hash": metadata["config_hash"],
        "created_at": metadata["created_at"],
    }


def _upsert_registry(cache_dir: Path, rows: list[dict[str, Any]]) -> None:
    path = cache_dir / "cache_registry.csv"
    keys = {(str(row["model_name"]), str(row["seed"]), str(row["period"])) for row in rows}
    existing = [
        row for row in _read_csv_rows(path)
        if (str(row.get("model_name")), str(row.get("seed")), str(row.get("period"))) not in keys
    ]
    merged = existing + rows
    merged.sort(key=lambda row: (str(row["period"]), str(row["model_name"]), _seed_sort_value(row["seed"])))
    _write_registry(path, merged)


def _selected_models(models: list[str]) -> list[str]:
    if "all" in models:
        return list(ENSEMBLE_DEFINITIONS)
    unknown = sorted(set(models) - set(ENSEMBLE_DEFINITIONS))
    if unknown:
        raise ValueError(f"Unknown model(s): {unknown}")
    return models


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--periods", nargs="+", default=DEFAULT_PERIODS, choices=DEFAULT_PERIODS)
    parser.add_argument("--models", nargs="+", default=["all"])
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--strict-monotonicity", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    registry_path = args.cache_dir / "cache_registry.csv"
    if not registry_path.exists():
        raise FileNotFoundError(f"Missing cache registry: {registry_path}")
    registry_rows = _read_registry(registry_path)
    ensemble_rows = []
    for period in args.periods:
        for model_name in _selected_models(args.models):
            ensemble_rows.append(
                _build_ensemble(
                    args.cache_dir,
                    registry_rows,
                    model_name,
                    period,
                    args.seeds,
                    args.overwrite,
                    args.strict_monotonicity,
                )
            )
    _upsert_registry(args.cache_dir, ensemble_rows)
    print(f"updated cache registry: {registry_path}", flush=True)


if __name__ == "__main__":
    main()
