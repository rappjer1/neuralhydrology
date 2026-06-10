"""Import pretrained dHBV predictions into a separate rating-curve cache.

This script intentionally writes to prediction_cache_dhbv_pretrained by default
and refuses to write to the main prediction_cache directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE_PREDICTIONS = ROOT / "experiments" / "results" / "dhbv" / "pretrained_full" / "dhbv_pretrained_full_predictions.npz"
DEFAULT_SOURCE_METADATA = ROOT / "experiments" / "results" / "dhbv" / "pretrained_full" / "dhbv_pretrained_full_metadata.json"
DEFAULT_OUTPUT_CACHE = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "prediction_cache_dhbv_pretrained"
FORBIDDEN_MAIN_CACHE = (ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "prediction_cache").resolve()
MODEL_NAME = "dhbv_pretrained"
SEED = "pretrained"
REQUIRED_FIELDS = ["basin_id", "sample_index_within_basin", "date", "observed_q_mm_d", "qsim_mm_d", "finite_observed", "finite_prediction"]


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def _write_npz_atomic(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("wb") as fp:
        np.savez_compressed(fp, **arrays)
    os.replace(tmp_path, path)


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as loaded:
        return {name: np.asarray(loaded[name]) for name in loaded.files}


def _cache_stem(period: str) -> str:
    return f"{period}__{MODEL_NAME}__seed{SEED}"


def _cache_paths(cache_dir: Path, period: str) -> tuple[Path, Path]:
    stem = _cache_stem(period)
    return cache_dir / f"{stem}.npz", cache_dir / f"{stem}.json"


def _read_registry(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def _write_registry(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = [
        "model_name",
        "model_family",
        "seed",
        "period",
        "cache_file",
        "metadata_file",
        "sample_count",
        "basin_count",
        "target_variable",
        "quantiles",
        "run_dir",
        "config_path",
        "config_hash",
        "created_at",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    os.replace(tmp_path, path)


def _upsert_registry(cache_dir: Path, row: dict[str, Any]) -> None:
    path = cache_dir / "cache_registry.csv"
    key = (str(row["model_name"]), str(row["seed"]), str(row["period"]))
    rows = [
        existing for existing in _read_registry(path)
        if (str(existing.get("model_name")), str(existing.get("seed")), str(existing.get("period"))) != key
    ]
    rows.append(row)
    rows.sort(key=lambda value: (str(value["period"]), str(value["model_name"]), str(value["seed"])))
    _write_registry(path, rows)


def _validate_source(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    missing = [name for name in REQUIRED_FIELDS if name not in arrays]
    if missing:
        raise ValueError(f"Source predictions missing required fields: {', '.join(missing)}")
    sample_count = int(arrays["basin_id"].shape[0])
    for name in REQUIRED_FIELDS:
        if arrays[name].shape[0] != sample_count:
            raise ValueError(f"Field {name} length {arrays[name].shape[0]} != {sample_count}")
    observed = np.asarray(arrays["observed_q_mm_d"], dtype=np.float64)
    predicted = np.asarray(arrays["qsim_mm_d"], dtype=np.float64)
    if not np.array_equal(arrays["finite_observed"].astype(bool), np.isfinite(observed)):
        raise ValueError("finite_observed mask does not match observed_q_mm_d")
    if not np.array_equal(arrays["finite_prediction"].astype(bool), np.isfinite(predicted)):
        raise ValueError("finite_prediction mask does not match qsim_mm_d")
    if np.any(~np.isfinite(observed)) or np.any(~np.isfinite(predicted)):
        raise ValueError("Source contains nonfinite observed or predicted values")
    basin_count = int(len(set(arrays["basin_id"].astype(str))))
    date_values = arrays["date"].astype(str).tolist()
    return {
        "sample_count": sample_count,
        "basin_count": basin_count,
        "date_start": min(date_values),
        "date_end": max(date_values),
    }


def _forbid_main_cache(cache_dir: Path) -> None:
    resolved = cache_dir.resolve()
    if resolved == FORBIDDEN_MAIN_CACHE:
        raise ValueError(f"Refusing to write to main prediction cache: {_relative(cache_dir)}")


def import_cache(args: argparse.Namespace) -> int:
    cache_dir = args.cache_dir.resolve()
    _forbid_main_cache(cache_dir)
    source_predictions = args.source_predictions.resolve()
    source_metadata = args.source_metadata.resolve()
    metadata = _read_json(source_metadata)
    arrays = _load_npz(source_predictions)
    validation = _validate_source(arrays)
    period = args.period or str(metadata.get("period") or "dmg_simulation")
    npz_path, json_path = _cache_paths(cache_dir, period)
    if npz_path.exists() and json_path.exists() and not args.overwrite:
        print(f"dHBV cache exists, skipping: {_relative(npz_path)}")
        return 0

    cache_arrays = {
        "basin_id": arrays["basin_id"].astype(str),
        "sample_index_within_basin": np.asarray(arrays["sample_index_within_basin"], dtype=np.int64),
        "date": arrays["date"].astype(str),
        "observed_q_mm_d": np.asarray(arrays["observed_q_mm_d"], dtype=np.float64),
        "qsim_mm_d": np.asarray(arrays["qsim_mm_d"], dtype=np.float64),
        "q050": np.asarray(arrays["qsim_mm_d"], dtype=np.float64),
        "finite_observed": arrays["finite_observed"].astype(bool),
        "finite_prediction": arrays["finite_prediction"].astype(bool),
    }
    if "period" in arrays:
        cache_arrays["period"] = arrays["period"].astype(str)

    created_at = datetime.now().isoformat(timespec="seconds")
    cache_metadata = {
        "model_name": MODEL_NAME,
        "model_family": "deterministic",
        "seed": SEED,
        "period": period,
        "target_variable": "QObs(mm/d)",
        "quantiles": [0.5],
        "run_dir": _relative(cache_dir),
        "checkpoint": metadata.get("checkpoint", ""),
        "config_path": metadata.get("config_path", ""),
        "config_hash": metadata.get("config_hash", ""),
        "sample_count": validation["sample_count"],
        "basin_count": validation["basin_count"],
        "cache_format": "npz+json",
        "created_at": created_at,
        "source_prediction_file": _relative(source_predictions),
        "source_metadata_file": _relative(source_metadata),
        "source_checkpoint": metadata.get("checkpoint", ""),
        "source_asset_dir": metadata.get("asset_dir", ""),
        "date_start": validation["date_start"],
        "date_end": validation["date_end"],
        "units": {
            "observed_q_mm_d": "mm/d",
            "qsim_mm_d": metadata.get("output_unit", "mm/d"),
            "source_target_unit": metadata.get("target_unit", ""),
        },
        "preprocessing_note": "Uses dMG/MHPI preprocessed CAMELS. This is not the same preprocessing path as the NeuralHydrology ensemble unless alignment checks prove a compatible basin/date/target mapping.",
        "alignment_note": "Imported only into separate prediction_cache_dhbv_pretrained directory.",
    }

    _write_npz_atomic(npz_path, cache_arrays)
    _write_json_atomic(json_path, cache_metadata)
    row = {
        "model_name": MODEL_NAME,
        "model_family": "deterministic",
        "seed": SEED,
        "period": period,
        "cache_file": _relative(npz_path),
        "metadata_file": _relative(json_path),
        "sample_count": validation["sample_count"],
        "basin_count": validation["basin_count"],
        "target_variable": "QObs(mm/d)",
        "quantiles": "0.5",
        "run_dir": _relative(cache_dir),
        "config_path": metadata.get("config_path", ""),
        "config_hash": metadata.get("config_hash", ""),
        "created_at": created_at,
    }
    _upsert_registry(cache_dir, row)
    print(f"wrote dHBV cache: {_relative(npz_path)}")
    print(f"wrote dHBV cache metadata: {_relative(json_path)}")
    print(f"updated dHBV cache registry: {_relative(cache_dir / 'cache_registry.csv')}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-predictions", type=Path, default=DEFAULT_SOURCE_PREDICTIONS)
    parser.add_argument("--source-metadata", type=Path, default=DEFAULT_SOURCE_METADATA)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_OUTPUT_CACHE)
    parser.add_argument("--period", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        return import_cache(args)
    except Exception as exc:
        print(f"import_dhbv_prediction_cache failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
