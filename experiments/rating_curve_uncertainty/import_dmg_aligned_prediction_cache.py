"""Import dMG-aligned predictions into a separate rating-curve cache."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE_DIR = ROOT / "experiments" / "results" / "dmg_aligned_benchmark" / "full_seed111"
DEFAULT_OUTPUT_DIR = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "prediction_cache_dmg_aligned"
DEFAULT_PERIOD = "dmg_simulation"
MODEL_NAMES = ("dmg_lstm", "dhbv")


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as loaded:
        return {name: np.asarray(loaded[name]) for name in loaded.files}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as fp:
        np.savez_compressed(fp, **arrays)
    os.replace(tmp, path)


def _arrays_equal(left: dict[str, np.ndarray], right: dict[str, np.ndarray]) -> bool:
    if set(left) != set(right):
        return False
    for key in left:
        left_array = np.asarray(left[key])
        right_array = np.asarray(right[key])
        if left_array.shape != right_array.shape or left_array.dtype != right_array.dtype:
            return False
        if np.issubdtype(left_array.dtype, np.floating):
            if not np.allclose(left_array, right_array, equal_nan=True, rtol=0.0, atol=0.0):
                return False
        elif not np.array_equal(left_array, right_array):
            return False
    return True


def _write_npz_if_needed(path: Path, arrays: dict[str, np.ndarray]) -> str:
    if path.exists():
        existing = _load_npz(path)
        if _arrays_equal(existing, arrays):
            print(f"skipped existing identical cache file: {_relative(path)}")
            return "skipped"
        raise FileExistsError(f"refusing to overwrite existing non-identical cache file: {path}")
    _write_npz(path, arrays)
    print(f"wrote {_relative(path)}")
    return "written"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_registry(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = [
        "model_name",
        "seed",
        "period",
        "cache_file",
        "source_dir",
        "source_prediction_file",
        "sample_count",
        "basin_count",
    ]
    tmp = path.with_suffix(path.suffix + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tmp.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def _read_registry(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def _upsert_registry(path: Path, rows: list[dict[str, Any]]) -> None:
    existing = _read_registry(path)
    by_key = {(row.get("model_name"), row.get("seed"), row.get("period")): row for row in existing}
    for row in rows:
        by_key[(row["model_name"], row["seed"], row["period"])] = row
    merged = sorted(by_key.values(), key=lambda row: (row.get("period", ""), row.get("model_name", ""), row.get("seed", "")))
    _write_registry(path, merged)


def _resolve_seed(args: argparse.Namespace) -> int:
    if args.seed is not None:
        return int(args.seed)
    match = re.search(r"seed(\d+)", str(args.source_dir))
    if match:
        return int(match.group(1))
    raise ValueError(f"could not infer seed from source directory: {args.source_dir}")


def _source_file_name(model_name: str, seed: int) -> str:
    return f"{model_name}_full_seed{seed}_predictions.npz"


def _config_path(model_name: str, seed: int) -> Path:
    return ROOT / "experiments" / "configs" / "dmg_aligned" / f"{model_name}_full_seed{seed}.yaml"


def import_cache(args: argparse.Namespace) -> int:
    rows: list[dict[str, Any]] = []
    seed = _resolve_seed(args)
    print(f"resolved seed: {seed}")
    source_dir = args.source_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    for model_name in MODEL_NAMES:
        file_name = _source_file_name(model_name, seed)
        source_path = source_dir / file_name
        arrays = _load_npz(source_path)
        required = ["basin_id", "date", "sample_index_within_basin", "observed_q_mm_d", "qsim_mm_d", "finite_observed", "finite_prediction"]
        missing = [field for field in required if field not in arrays]
        if missing:
            raise ValueError(f"{source_path} missing fields: {missing}")
        cache_arrays = {field: arrays[field] for field in required}
        cache_arrays["q050"] = np.asarray(arrays["qsim_mm_d"], dtype=np.float64)
        cache_arrays["period"] = np.full(cache_arrays["basin_id"].shape, args.period, dtype="<U32")
        stem = f"{args.period}__{model_name}__seed{seed}"
        cache_path = output_dir / f"{stem}.npz"
        metadata_path = output_dir / f"{stem}.json"
        config_path = _config_path(model_name, seed)
        status = _write_npz_if_needed(cache_path, cache_arrays)
        date_values = cache_arrays["date"].astype(str).tolist()
        metadata = {
            "model_name": model_name,
            "model_family": "deterministic",
            "seed": str(seed),
            "period": args.period,
            "target_variable": "QObs(mm/d)",
            "quantiles": [0.5],
            "run_dir": _relative(output_dir),
            "sample_count": int(cache_arrays["basin_id"].shape[0]),
            "basin_count": int(len(set(cache_arrays["basin_id"].astype(str)))),
            "date_start": min(date_values),
            "date_end": max(date_values),
            "warmup": 365,
            "units": "mm/day",
            "dmg_data_bundle": "data/external/dmg_camels/1-camels",
            "source_dir": _relative(source_dir),
            "source_prediction_file": _relative(source_path.resolve()),
            "model_config_path": _relative(config_path.resolve()),
            "model_config_hash": _sha256(config_path),
            "benchmark_note": "dMG-aligned benchmark, not NeuralHydrology target basis.",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "config_path": _relative(config_path.resolve()),
            "config_hash": _sha256(config_path),
            "cache_write_status": status,
        }
        if status == "written" or not metadata_path.exists():
            _write_json(metadata_path, metadata)
            print(f"wrote {_relative(metadata_path)}")
        else:
            print(f"kept existing metadata file: {_relative(metadata_path)}")
        rows.append(
            {
                "model_name": model_name,
                "seed": str(seed),
                "period": args.period,
                "cache_file": _relative(cache_path),
                "source_dir": _relative(source_dir),
                "source_prediction_file": _relative(source_path.resolve()),
                "sample_count": metadata["sample_count"],
                "basin_count": metadata["basin_count"],
            }
        )
    _upsert_registry(output_dir / "cache_registry.csv", rows)
    print(f"wrote {_relative(output_dir / 'cache_registry.csv')}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--period", default=DEFAULT_PERIOD)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    return import_cache(args)


if __name__ == "__main__":
    raise SystemExit(main())
