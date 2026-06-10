"""Build a dHBV prediction cache using NeuralHydrology observed targets.

Predictions come from the pretrained dMG/MHPI dHBV export. Observed targets are
copied from the NeuralHydrology rating-curve cache by exact basin/date match.
This is not a same-preprocessing benchmark because dHBV forcings/preprocessing
still differ.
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
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DHBV_EXPORT = ROOT / "experiments" / "results" / "dhbv" / "pretrained_full" / "dhbv_pretrained_full_predictions.npz"
DEFAULT_NH_CACHE = (
    ROOT
    / "experiments"
    / "results"
    / "rating_curve_uncertainty"
    / "prediction_cache"
    / "test__standard_cudalstm_ensemble__seedensemble.npz"
)
DEFAULT_NH_METADATA = (
    ROOT
    / "experiments"
    / "results"
    / "rating_curve_uncertainty"
    / "prediction_cache"
    / "test__standard_cudalstm_ensemble__seedensemble.json"
)
DEFAULT_AUDIT_JSON = (
    ROOT
    / "experiments"
    / "results"
    / "rating_curve_uncertainty"
    / "full_eval_dhbv_overlap"
    / "dhbv_target_alignment_audit.json"
)
DEFAULT_OUTPUT_DIR = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "prediction_cache_dhbv_on_nh_target"
DEFAULT_PERIOD = "test_overlap_dhbv"
DEFAULT_MODEL_NAME = "dhbv_pretrained_on_nh_target"
DEFAULT_SEED = "pretrained"


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as loaded:
        return {name: np.asarray(loaded[name]) for name in loaded.files}


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def _write_npz_atomic(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("wb") as fp:
        np.savez_compressed(fp, **arrays)
    os.replace(tmp_path, path)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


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


def _sample_index_within_basin(basin_ids: np.ndarray) -> np.ndarray:
    counters: dict[str, int] = {}
    result = np.empty(basin_ids.shape[0], dtype=np.int64)
    for idx, basin in enumerate(basin_ids.astype(str)):
        current = counters.get(basin, 0)
        result[idx] = current
        counters[basin] = current + 1
    return result


def _as_dhbv_frame(arrays: dict[str, np.ndarray]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "row_order": np.arange(arrays["basin_id"].shape[0], dtype=np.int64),
            "basin_id": arrays["basin_id"].astype(str),
            "date": arrays["date"].astype(str),
            "dhbv_observed_q_mm_d": np.asarray(arrays["observed_q_mm_d"], dtype=np.float64),
            "qsim_mm_d": np.asarray(arrays["qsim_mm_d"], dtype=np.float64),
        }
    )


def _as_nh_frame(arrays: dict[str, np.ndarray]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "basin_id": arrays["basin_id"].astype(str),
            "date": arrays["date"].astype(str),
            "nh_observed_q_mm_d": np.asarray(arrays["observed_q_mm_d"], dtype=np.float64),
        }
    )


def _check_duplicates(frame: pd.DataFrame, label: str) -> None:
    duplicate_count = int(frame.duplicated(["basin_id", "date"]).sum())
    if duplicate_count:
        raise ValueError(f"{label} has {duplicate_count} duplicate basin/date rows")


def _cache_paths(output_dir: Path, period: str, model_name: str, seed: str) -> tuple[Path, Path]:
    stem = f"{period}__{model_name}__seed{seed}"
    return output_dir / f"{stem}.npz", output_dir / f"{stem}.json"


def _audit_allows_build(audit: dict[str, Any]) -> bool:
    return int(audit.get("matched_row_count", -1)) == int(audit.get("dhbv_row_count", -2))


def build_cache(args: argparse.Namespace) -> int:
    output_dir = args.output_dir.resolve()
    npz_path, json_path = _cache_paths(output_dir, args.period, DEFAULT_MODEL_NAME, DEFAULT_SEED)
    if npz_path.exists() and json_path.exists() and not args.overwrite:
        print(f"cache already exists: {_relative(npz_path)}")
        return 0

    if args.require_audit and args.audit_json.exists():
        audit = _read_json(args.audit_json)
        if not _audit_allows_build(audit):
            raise ValueError("Audit does not show full dHBV basin/date coverage; refusing to build aligned cache")
    elif args.require_audit:
        raise FileNotFoundError(f"Audit JSON not found: {args.audit_json}")

    dhbv = _as_dhbv_frame(_load_npz(args.dhbv_export))
    nh = _as_nh_frame(_load_npz(args.nh_cache))
    _check_duplicates(dhbv, "dHBV export")
    _check_duplicates(nh, "NeuralHydrology cache")
    matched = dhbv.merge(nh, on=["basin_id", "date"], how="inner", validate="one_to_one")
    if len(matched) != len(dhbv):
        raise ValueError(f"Only matched {len(matched)} of {len(dhbv)} dHBV rows; refusing partial aligned cache")
    matched = matched.sort_values("row_order")

    basin_ids = matched["basin_id"].to_numpy(dtype=str)
    dates = matched["date"].to_numpy(dtype=str)
    observed = matched["nh_observed_q_mm_d"].to_numpy(dtype=np.float64)
    prediction = matched["qsim_mm_d"].to_numpy(dtype=np.float64)
    arrays = {
        "basin_id": basin_ids,
        "date": dates,
        "sample_index_within_basin": _sample_index_within_basin(basin_ids),
        "observed_q_mm_d": observed,
        "qsim_mm_d": prediction,
        "q050": prediction,
        "finite_observed": np.isfinite(observed),
        "finite_prediction": np.isfinite(prediction),
        "period": np.full(basin_ids.shape, args.period, dtype="<U32"),
    }
    _write_npz_atomic(npz_path, arrays)

    nh_metadata = _read_json(args.nh_metadata) if args.nh_metadata.exists() else {}
    date_list = dates.astype(str).tolist()
    metadata = {
        "model_name": DEFAULT_MODEL_NAME,
        "model_family": "deterministic",
        "seed": DEFAULT_SEED,
        "period": args.period,
        "target_variable": nh_metadata.get("target_variable", "QObs(mm/d)"),
        "quantiles": [0.5],
        "run_dir": _relative(output_dir),
        "checkpoint": "data\\external\\dmg_pretrained\\2-dhbv\\2-dhbv\\hbv_ep50.pt",
        "config_path": nh_metadata.get("config_path", ""),
        "config_hash": nh_metadata.get("config_hash", ""),
        "sample_count": int(len(matched)),
        "basin_count": int(matched["basin_id"].nunique()),
        "date_start": str(min(date_list)),
        "date_end": str(max(date_list)),
        "cache_format": "npz+json",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_dhbv_prediction_export": _relative(args.dhbv_export.resolve()),
        "source_nh_target_cache": _relative(args.nh_cache.resolve()),
        "source_nh_metadata": _relative(args.nh_metadata.resolve()),
        "target_alignment": "exact_basin_id_date_match",
        "observed_target_source": "NeuralHydrology rating-curve prediction cache",
        "prediction_source": "pretrained dMG/MHPI dHBV",
        "preprocessing_note": "Predictions use dMG/MHPI dHBV forcings/preprocessing; observed targets use NeuralHydrology cache rows.",
        "benchmark_note": "External-preprocessing dHBV prediction evaluated against the same NH observed target; not a fully aligned same-data benchmark.",
    }
    _write_json_atomic(json_path, metadata)
    registry_row = {
        "model_name": metadata["model_name"],
        "model_family": metadata["model_family"],
        "seed": metadata["seed"],
        "period": metadata["period"],
        "cache_file": _relative(npz_path),
        "metadata_file": _relative(json_path),
        "sample_count": metadata["sample_count"],
        "basin_count": metadata["basin_count"],
        "target_variable": metadata["target_variable"],
        "quantiles": "0.5",
        "run_dir": metadata["run_dir"],
        "config_path": metadata["config_path"],
        "config_hash": metadata["config_hash"],
        "created_at": metadata["created_at"],
    }
    _write_registry(output_dir / "cache_registry.csv", [registry_row])
    print(f"matched rows: {len(matched)}")
    print(f"wrote dHBV-on-NH-target cache: {_relative(npz_path)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dhbv-export", type=Path, default=DEFAULT_DHBV_EXPORT)
    parser.add_argument("--nh-cache", type=Path, default=DEFAULT_NH_CACHE)
    parser.add_argument("--nh-metadata", type=Path, default=DEFAULT_NH_METADATA)
    parser.add_argument("--audit-json", type=Path, default=DEFAULT_AUDIT_JSON)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--period", default=DEFAULT_PERIOD)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--require-audit", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    try:
        return build_cache(args)
    except Exception as exc:
        print(f"build_dhbv_on_nh_target_cache failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
