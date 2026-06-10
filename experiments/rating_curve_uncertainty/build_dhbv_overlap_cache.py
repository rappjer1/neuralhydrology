"""Build overlap-period caches for dHBV and existing LSTM ensembles.

The output cache contains only basin/date rows where pretrained dHBV has
post-warmup predictions. It writes to a new cache directory and does not touch
the main prediction_cache.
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
DEFAULT_MAIN_CACHE = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "prediction_cache"
DEFAULT_DHBV_CACHE = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "prediction_cache_dhbv_pretrained" / "dmg_simulation__dhbv_pretrained__seedpretrained.npz"
DEFAULT_DHBV_METADATA = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "prediction_cache_dhbv_pretrained" / "dmg_simulation__dhbv_pretrained__seedpretrained.json"
DEFAULT_OUTPUT_CACHE = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "prediction_cache_dhbv_overlap"
DEFAULT_PERIOD = "test_overlap_dhbv"
MODEL_SPECS = {
    "standard_cudalstm_ensemble": {
        "npz": "test__standard_cudalstm_ensemble__seedensemble.npz",
        "json": "test__standard_cudalstm_ensemble__seedensemble.json",
    },
    "classicallstm_ensemble": {
        "npz": "test__classicallstm_ensemble__seedensemble.npz",
        "json": "test__classicallstm_ensemble__seedensemble.json",
    },
}
REQUIRED_COMMON_FIELDS = ["basin_id", "sample_index_within_basin", "date", "observed_q_mm_d", "finite_observed", "finite_prediction"]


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


def _cache_paths(output_dir: Path, period: str, model_name: str, seed: str) -> tuple[Path, Path]:
    stem = f"{period}__{model_name}__seed{seed}"
    return output_dir / f"{stem}.npz", output_dir / f"{stem}.json"


def _row_keys(arrays: dict[str, np.ndarray]) -> np.ndarray:
    return np.char.add(np.char.add(arrays["basin_id"].astype(str), "|"), arrays["date"].astype(str))


def _source_index(arrays: dict[str, np.ndarray]) -> dict[str, int]:
    keys = _row_keys(arrays)
    if len(np.unique(keys)) != keys.size:
        raise ValueError("Source cache contains duplicate basin/date keys")
    return {str(key): int(idx) for idx, key in enumerate(keys)}


def _take_source_rows(source: dict[str, np.ndarray], wanted_keys: np.ndarray) -> np.ndarray:
    index = _source_index(source)
    positions = np.empty(wanted_keys.shape[0], dtype=np.int64)
    missing = []
    for idx, key in enumerate(wanted_keys.astype(str)):
        position = index.get(str(key))
        if position is None:
            missing.append(str(key))
            if len(missing) >= 10:
                break
        else:
            positions[idx] = position
    if missing:
        raise KeyError(f"Missing {len(missing)} requested dHBV overlap keys in source cache; examples={missing[:5]}")
    return positions


def _sample_index_within_basin(basin_ids: np.ndarray) -> np.ndarray:
    counters: dict[str, int] = {}
    result = np.empty(basin_ids.shape[0], dtype=np.int64)
    for idx, basin in enumerate(basin_ids.astype(str)):
        current = counters.get(basin, 0)
        result[idx] = current
        counters[basin] = current + 1
    return result


def _observed_agreement(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    ref = np.asarray(reference, dtype=np.float64)
    cand = np.asarray(candidate, dtype=np.float64)
    valid = np.isfinite(ref) & np.isfinite(cand)
    diff = np.abs(ref[valid] - cand[valid])
    if diff.size == 0:
        return {
            "valid_count": 0,
            "median_abs_diff": float("nan"),
            "mean_abs_diff": float("nan"),
            "p95_abs_diff": float("nan"),
            "max_abs_diff": float("nan"),
            "material_difference": True,
        }
    max_diff = float(np.max(diff))
    return {
        "valid_count": int(diff.size),
        "median_abs_diff": float(np.median(diff)),
        "mean_abs_diff": float(np.mean(diff)),
        "p95_abs_diff": float(np.percentile(diff, 95)),
        "max_abs_diff": max_diff,
        "material_difference": bool(max_diff > 1.0e-6),
    }


def _common_arrays(source: dict[str, np.ndarray], positions: np.ndarray | None = None) -> dict[str, np.ndarray]:
    arrays = source if positions is None else {name: value[positions] for name, value in source.items()}
    observed = np.asarray(arrays["observed_q_mm_d"], dtype=np.float64)
    return {
        "basin_id": arrays["basin_id"].astype(str),
        "sample_index_within_basin": _sample_index_within_basin(arrays["basin_id"].astype(str)),
        "date": arrays["date"].astype(str),
        "observed_q_mm_d": observed,
        "finite_observed": np.isfinite(observed),
    }


def _prediction_fields(source: dict[str, np.ndarray], metadata: dict[str, Any], positions: np.ndarray | None = None) -> dict[str, np.ndarray]:
    arrays = source if positions is None else {name: value[positions] for name, value in source.items()}
    family = str(metadata["model_family"])
    fields: dict[str, np.ndarray] = {}
    if family == "deterministic":
        prediction = np.asarray(arrays["qsim_mm_d"], dtype=np.float64)
        fields["qsim_mm_d"] = prediction
        fields["q050"] = prediction
        fields["finite_prediction"] = np.isfinite(prediction)
    else:
        finite_parts = []
        for quantile in [float(value) for value in metadata["quantiles"]]:
            field = f"q{quantile:.2f}".replace(".", "")
            prediction = np.asarray(arrays[field], dtype=np.float64)
            fields[field] = prediction
            finite_parts.append(np.isfinite(prediction))
        fields["finite_prediction"] = np.all(np.stack(finite_parts, axis=0), axis=0)
    return fields


def _threshold_config(metadata: dict[str, Any]) -> tuple[str, str]:
    config_path = str(metadata.get("config_path", ""))
    config_hash = str(metadata.get("config_hash", ""))
    first_path = config_path.split(";")[0] if config_path else ""
    first_hash = config_hash.split(";")[0] if config_hash else ""
    return first_path, first_hash


def _write_model_cache(
    output_dir: Path,
    period: str,
    model_name: str,
    seed: str,
    source_npz: Path,
    source_metadata_path: Path,
    source_metadata: dict[str, Any],
    arrays: dict[str, np.ndarray],
    agreement: dict[str, Any],
    threshold_config_path: str,
    threshold_config_hash: str,
    overwrite: bool,
) -> dict[str, Any]:
    npz_path, json_path = _cache_paths(output_dir, period, model_name, seed)
    if npz_path.exists() and json_path.exists() and not overwrite:
        metadata = _read_json(json_path)
    else:
        _write_npz_atomic(npz_path, arrays)
        dates = arrays["date"].astype(str).tolist()
        metadata = {
            "model_name": model_name,
            "model_family": source_metadata["model_family"],
            "seed": seed,
            "period": period,
            "target_variable": source_metadata.get("target_variable", "QObs(mm/d)"),
            "quantiles": [float(value) for value in source_metadata["quantiles"]],
            "run_dir": _relative(output_dir),
            "checkpoint": source_metadata.get("checkpoint", ""),
            "config_path": threshold_config_path,
            "config_hash": threshold_config_hash,
            "source_config_path": source_metadata.get("config_path", ""),
            "source_config_hash": source_metadata.get("config_hash", ""),
            "sample_count": int(arrays["basin_id"].shape[0]),
            "basin_count": int(len(set(arrays["basin_id"].astype(str)))),
            "cache_format": "npz+json",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "source_cache_file": _relative(source_npz),
            "source_metadata_file": _relative(source_metadata_path),
            "overlap_method": "subset_to_exact_dhbv_basin_date_rows",
            "date_start": str(min(dates)),
            "date_end": str(max(dates)),
            "observed_target_agreement_vs_dhbv": agreement,
            "preprocessing_note": "dHBV uses dMG/MHPI preprocessed CAMELS; LSTM ensembles use NeuralHydrology cache preprocessing.",
        }
        _write_json_atomic(json_path, metadata)

    return {
        "model_name": metadata["model_name"],
        "model_family": metadata["model_family"],
        "seed": metadata["seed"],
        "period": metadata["period"],
        "cache_file": _relative(npz_path),
        "metadata_file": _relative(json_path),
        "sample_count": metadata["sample_count"],
        "basin_count": metadata["basin_count"],
        "target_variable": metadata["target_variable"],
        "quantiles": ";".join(str(q) for q in metadata["quantiles"]),
        "run_dir": metadata["run_dir"],
        "config_path": metadata["config_path"],
        "config_hash": metadata["config_hash"],
        "created_at": metadata["created_at"],
    }


def build_overlap(args: argparse.Namespace) -> int:
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    dhbv_npz = args.dhbv_cache.resolve()
    dhbv_metadata_path = args.dhbv_metadata.resolve()
    dhbv = _load_npz(dhbv_npz)
    dhbv_metadata = _read_json(dhbv_metadata_path)
    for field in REQUIRED_COMMON_FIELDS + ["qsim_mm_d"]:
        if field not in dhbv:
            raise ValueError(f"dHBV cache missing field {field}")

    wanted_keys = _row_keys(dhbv)
    if len(np.unique(wanted_keys)) != wanted_keys.size:
        raise ValueError("dHBV cache contains duplicate basin/date keys")
    date_values = dhbv["date"].astype(str)
    basin_values = dhbv["basin_id"].astype(str)
    print(f"dHBV overlap rows: {wanted_keys.size}")
    print(f"dHBV basins: {len(set(basin_values))}")
    print(f"dHBV date range: {min(date_values)} to {max(date_values)}")

    standard_meta_path = args.main_cache.resolve() / MODEL_SPECS["standard_cudalstm_ensemble"]["json"]
    standard_meta = _read_json(standard_meta_path)
    threshold_config_path, threshold_config_hash = _threshold_config(standard_meta)
    rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    dhbv_arrays = {
        **_common_arrays(dhbv),
        **_prediction_fields(dhbv, dhbv_metadata),
        "period": np.full(wanted_keys.shape, args.period, dtype="<U32"),
    }
    dhbv_agreement = _observed_agreement(dhbv["observed_q_mm_d"], dhbv["observed_q_mm_d"])
    rows.append(
        _write_model_cache(
            output_dir,
            args.period,
            "dhbv_pretrained",
            "pretrained",
            dhbv_npz,
            dhbv_metadata_path,
            dhbv_metadata,
            dhbv_arrays,
            dhbv_agreement,
            threshold_config_path,
            threshold_config_hash,
            args.overwrite,
        )
    )
    summary_rows.append({"model_name": "dhbv_pretrained", **dhbv_agreement})

    for model_name, spec in MODEL_SPECS.items():
        source_npz = args.main_cache.resolve() / spec["npz"]
        source_json = args.main_cache.resolve() / spec["json"]
        source = _load_npz(source_npz)
        source_meta = _read_json(source_json)
        positions = _take_source_rows(source, wanted_keys)
        subset_common = _common_arrays(source, positions)
        agreement = _observed_agreement(dhbv["observed_q_mm_d"], subset_common["observed_q_mm_d"])
        model_arrays = {
            **subset_common,
            **_prediction_fields(source, source_meta, positions),
            "period": np.full(wanted_keys.shape, args.period, dtype="<U32"),
        }
        rows.append(
            _write_model_cache(
                output_dir,
                args.period,
                model_name,
                "ensemble",
                source_npz,
                source_json,
                source_meta,
                model_arrays,
                agreement,
                threshold_config_path,
                threshold_config_hash,
                args.overwrite,
            )
        )
        summary_rows.append({"model_name": model_name, **agreement})
        print(
            f"{model_name} observed agreement vs dHBV: "
            f"median_abs={agreement['median_abs_diff']:.6g} "
            f"max_abs={agreement['max_abs_diff']:.6g} material={agreement['material_difference']}"
        )

    _write_registry(output_dir / "cache_registry.csv", rows)
    _write_json_atomic(
        output_dir / "overlap_build_metadata.json",
        {
            "period": args.period,
            "output_dir": _relative(output_dir),
            "dhbv_cache": _relative(dhbv_npz),
            "main_cache": _relative(args.main_cache.resolve()),
            "date_start": str(min(date_values)),
            "date_end": str(max(date_values)),
            "sample_count": int(wanted_keys.size),
            "basin_count": int(len(set(basin_values))),
            "overlap_method": "subset_lstm_ensemble_caches_to_exact_dhbv_basin_date_rows",
            "threshold_config_path": threshold_config_path,
            "threshold_config_hash": threshold_config_hash,
            "observed_target_agreement": summary_rows,
            "strict_observed_target_match": bool(all(not row["material_difference"] for row in summary_rows)),
            "preprocessing_note": "dHBV is external-preprocessing unless observed targets match closely.",
        },
    )
    print(f"wrote overlap cache registry: {_relative(output_dir / 'cache_registry.csv')}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dhbv-cache", type=Path, default=DEFAULT_DHBV_CACHE)
    parser.add_argument("--dhbv-metadata", type=Path, default=DEFAULT_DHBV_METADATA)
    parser.add_argument("--main-cache", type=Path, default=DEFAULT_MAIN_CACHE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_CACHE)
    parser.add_argument("--period", default=DEFAULT_PERIOD)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        return build_overlap(args)
    except Exception as exc:
        print(f"build_dhbv_overlap_cache failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
