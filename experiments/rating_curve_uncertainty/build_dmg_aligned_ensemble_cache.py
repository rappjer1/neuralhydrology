"""Build dMG-aligned seed-ensemble caches and baseline metrics."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_DIR = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "prediction_cache_dmg_aligned_epoch20"
DEFAULT_PERIOD = "dmg_simulation"
DEFAULT_SEEDS = [111, 222, 333]
MODEL_FAMILIES = {
    "dmg_lstm": "dmg_lstm_ensemble",
    "dhbv": "dhbv_ensemble",
}
REQUIRED_FIELDS = [
    "basin_id",
    "date",
    "sample_index_within_basin",
    "observed_q_mm_d",
    "qsim_mm_d",
    "finite_observed",
    "finite_prediction",
]
OBS_TOLERANCE = 1.0e-8


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as loaded:
        return {name: np.asarray(loaded[name]) for name in loaded.files}


def _write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as fp:
        np.savez_compressed(fp, **arrays)
    os.replace(tmp, path)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    columns: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                columns.append(key)
                seen.add(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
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
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def _upsert_registry(path: Path, rows: list[dict[str, Any]]) -> None:
    existing = _read_registry(path)
    by_key = {(row.get("model_name"), row.get("seed"), row.get("period")): row for row in existing}
    for row in rows:
        by_key[(row["model_name"], row["seed"], row["period"])] = row
    merged = sorted(by_key.values(), key=lambda row: (row.get("period", ""), row.get("model_name", ""), row.get("seed", "")))
    _write_registry(path, merged)


def _source_cache_path(cache_dir: Path, period: str, model_name: str, seed: int) -> Path:
    return cache_dir / f"{period}__{model_name}__seed{seed}.npz"


def _ensemble_cache_paths(cache_dir: Path, period: str, ensemble_name: str) -> tuple[Path, Path]:
    stem = f"{period}__{ensemble_name}__seedensemble"
    return cache_dir / f"{stem}.npz", cache_dir / f"{stem}.json"


def _assert_required(path: Path, arrays: dict[str, np.ndarray]) -> None:
    missing = [field for field in REQUIRED_FIELDS if field not in arrays]
    if missing:
        raise ValueError(f"{path} missing required fields: {missing}")


def _assert_equal_array(name: str, reference: np.ndarray, candidate: np.ndarray, path: Path) -> None:
    if reference.shape != candidate.shape:
        raise ValueError(f"{name} shape mismatch for {path}: {reference.shape} != {candidate.shape}")
    if not np.array_equal(reference, candidate):
        raise ValueError(f"{name} value mismatch for {path}")


def _assert_bool_equal(name: str, reference: np.ndarray, candidate: np.ndarray, path: Path) -> None:
    left = np.asarray(reference, dtype=bool)
    right = np.asarray(candidate, dtype=bool)
    if left.shape != right.shape or not np.array_equal(left, right):
        raise ValueError(f"{name} mask mismatch for {path}")


def _arrays_equal(left: dict[str, np.ndarray], right: dict[str, np.ndarray]) -> bool:
    if set(left) != set(right):
        return False
    for key in left:
        a = np.asarray(left[key])
        b = np.asarray(right[key])
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        if np.issubdtype(a.dtype, np.floating):
            if not np.allclose(a, b, rtol=0.0, atol=0.0, equal_nan=True):
                return False
        elif not np.array_equal(a, b):
            return False
    return True


def _write_npz_if_needed(path: Path, arrays: dict[str, np.ndarray]) -> str:
    if path.exists():
        existing = _load_npz(path)
        if _arrays_equal(existing, arrays):
            print(f"skipped existing identical ensemble cache: {_relative(path)}")
            return "skipped"
        raise FileExistsError(f"refusing to overwrite non-identical ensemble cache: {path}")
    _write_npz(path, arrays)
    print(f"wrote ensemble cache: {_relative(path)}")
    return "written"


def _metric_values(obs_values: np.ndarray, pred_values: np.ndarray) -> dict[str, float]:
    obs = np.asarray(obs_values, dtype=np.float64)
    pred = np.asarray(pred_values, dtype=np.float64)
    valid = np.isfinite(obs) & np.isfinite(pred)
    obs = obs[valid]
    pred = pred[valid]
    if obs.size < 2:
        return {"sample_count": int(obs.size), "nse": math.nan, "kge": math.nan, "mae": math.nan, "rmse": math.nan, "bias": math.nan}
    err = pred - obs
    denom = float(np.sum((obs - np.mean(obs)) ** 2))
    nse = math.nan if denom == 0 else 1.0 - float(np.sum(err**2)) / denom
    corr = float(np.corrcoef(obs, pred)[0, 1]) if np.std(obs) > 0 and np.std(pred) > 0 else math.nan
    alpha = math.nan if np.std(obs) == 0 else float(np.std(pred) / np.std(obs))
    beta = math.nan if np.mean(obs) == 0 else float(np.mean(pred) / np.mean(obs))
    kge = 1.0 - float(np.sqrt((corr - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))
    return {
        "sample_count": int(obs.size),
        "nse": float(nse),
        "kge": float(kge),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "bias": float(np.mean(err)),
    }


def _baseline_metrics(model_name: str, seed: str, period: str, arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    obs = np.asarray(arrays["observed_q_mm_d"], dtype=np.float64)
    pred = np.asarray(arrays["qsim_mm_d"], dtype=np.float64)
    basin_ids = arrays["basin_id"].astype(str)
    aggregate = _metric_values(obs, pred)
    per_basin_nse: list[float] = []
    per_basin_kge: list[float] = []
    per_basin_mae: list[float] = []
    for basin in np.unique(basin_ids):
        mask = basin_ids == basin
        metrics = _metric_values(obs[mask], pred[mask])
        per_basin_nse.append(metrics["nse"])
        per_basin_kge.append(metrics["kge"])
        per_basin_mae.append(metrics["mae"])
    return {
        "model_name": model_name,
        "seed": seed,
        "period": period,
        "sample_count": aggregate["sample_count"],
        "basin_count": int(len(np.unique(basin_ids))),
        "aggregate_nse": aggregate["nse"],
        "aggregate_kge": aggregate["kge"],
        "aggregate_mae": aggregate["mae"],
        "aggregate_rmse": aggregate["rmse"],
        "aggregate_bias": aggregate["bias"],
        "median_per_basin_nse": float(np.nanmedian(per_basin_nse)),
        "median_per_basin_kge": float(np.nanmedian(per_basin_kge)),
        "median_per_basin_mae": float(np.nanmedian(per_basin_mae)),
    }


def _load_seed_caches(cache_dir: Path, period: str, model_name: str, seeds: list[int]) -> list[tuple[int, Path, dict[str, np.ndarray]]]:
    loaded: list[tuple[int, Path, dict[str, np.ndarray]]] = []
    for seed in seeds:
        path = _source_cache_path(cache_dir, period, model_name, seed)
        arrays = _load_npz(path)
        _assert_required(path, arrays)
        loaded.append((seed, path, arrays))
    return loaded


def _validate_seed_alignment(
    model_name: str,
    loaded: list[tuple[int, Path, dict[str, np.ndarray]]],
) -> dict[str, Any]:
    _, first_path, first = loaded[0]
    reference_obs = np.asarray(first["observed_q_mm_d"], dtype=np.float64)
    reference_finite_observed = np.asarray(first["finite_observed"], dtype=bool)
    per_seed_stats: list[dict[str, Any]] = []
    max_abs_diff = 0.0
    p95_abs_diff = 0.0
    for seed, path, arrays in loaded:
        _assert_equal_array("basin_id", first["basin_id"].astype(str), arrays["basin_id"].astype(str), path)
        _assert_equal_array("date", first["date"].astype(str), arrays["date"].astype(str), path)
        _assert_equal_array(
            "sample_index_within_basin",
            np.asarray(first["sample_index_within_basin"], dtype=np.int64),
            np.asarray(arrays["sample_index_within_basin"], dtype=np.int64),
            path,
        )
        _assert_bool_equal("finite_observed", reference_finite_observed, arrays["finite_observed"], path)
        obs = np.asarray(arrays["observed_q_mm_d"], dtype=np.float64)
        diff = np.abs(reference_obs - obs)
        seed_max = float(np.nanmax(diff))
        seed_p95 = float(np.nanpercentile(diff, 95))
        if seed_max > OBS_TOLERANCE:
            raise ValueError(
                f"{model_name} observed_q_mm_d mismatch for seed {seed}: max_abs_diff={seed_max} > {OBS_TOLERANCE}"
            )
        max_abs_diff = max(max_abs_diff, seed_max)
        p95_abs_diff = max(p95_abs_diff, seed_p95)
        per_seed_stats.append(
            {
                "seed": int(seed),
                "source_cache_file": _relative(path),
                "observed_max_abs_diff_vs_seed_reference": seed_max,
                "observed_p95_abs_diff_vs_seed_reference": seed_p95,
                "finite_prediction_count": int(np.sum(np.asarray(arrays["finite_prediction"], dtype=bool))),
                "nonfinite_prediction_count": int(np.sum(~np.isfinite(np.asarray(arrays["qsim_mm_d"], dtype=np.float64)))),
            }
        )
    return {
        "reference_source_cache_file": _relative(first_path),
        "observed_tolerance": OBS_TOLERANCE,
        "max_abs_diff": max_abs_diff,
        "p95_abs_diff": p95_abs_diff,
        "per_seed": per_seed_stats,
    }


def _build_ensemble_for_model(
    cache_dir: Path,
    period: str,
    model_name: str,
    ensemble_name: str,
    seeds: list[int],
) -> tuple[dict[str, Any], dict[str, np.ndarray], list[dict[str, Any]]]:
    loaded = _load_seed_caches(cache_dir, period, model_name, seeds)
    alignment_stats = _validate_seed_alignment(model_name, loaded)
    _, _, first = loaded[0]
    prediction_stack = np.stack(
        [np.asarray(arrays["qsim_mm_d"], dtype=np.float64) for _, _, arrays in loaded],
        axis=0,
    )
    qsim = np.mean(prediction_stack, axis=0)
    finite_prediction = np.all(np.isfinite(prediction_stack), axis=0) & np.isfinite(qsim)
    observed = np.asarray(first["observed_q_mm_d"], dtype=np.float64)
    arrays = {
        "basin_id": first["basin_id"].astype(str),
        "date": first["date"].astype(str),
        "sample_index_within_basin": np.asarray(first["sample_index_within_basin"], dtype=np.int64),
        "observed_q_mm_d": observed,
        "qsim_mm_d": qsim,
        "finite_observed": np.asarray(first["finite_observed"], dtype=bool),
        "finite_prediction": finite_prediction,
        "q050": qsim,
        "period": np.full(first["basin_id"].shape, period, dtype="<U32"),
    }
    ensemble_path, metadata_path = _ensemble_cache_paths(cache_dir, period, ensemble_name)
    write_status = _write_npz_if_needed(ensemble_path, arrays)
    source_cache_files = [_relative(path) for _, path, _ in loaded]
    metadata = {
        "model_name": ensemble_name,
        "model_family": "deterministic",
        "period": period,
        "seed": "ensemble",
        "seeds": seeds,
        "ensemble_method": "arithmetic_mean_qsim",
        "source_cache_files": source_cache_files,
        "sample_count": int(arrays["basin_id"].shape[0]),
        "basin_count": int(len(np.unique(arrays["basin_id"].astype(str)))),
        "observed_target_alignment_stats": alignment_stats,
        "prediction_finite_counts": {
            "seed_prediction_finite_all_count": int(np.sum(np.all(np.isfinite(prediction_stack), axis=0))),
            "ensemble_finite_prediction_count": int(np.sum(finite_prediction)),
            "ensemble_nonfinite_prediction_count": int(np.sum(~finite_prediction)),
        },
        "units": "mm/day",
        "target_variable": "QObs(mm/d)",
        "quantiles": [0.5],
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "cache_write_status": write_status,
    }
    _write_json(metadata_path, metadata)
    print(f"wrote ensemble metadata: {_relative(metadata_path)}")
    registry_row = {
        "model_name": ensemble_name,
        "seed": "ensemble",
        "period": period,
        "cache_file": _relative(ensemble_path),
        "source_dir": _relative(cache_dir),
        "source_prediction_file": ";".join(source_cache_files),
        "sample_count": metadata["sample_count"],
        "basin_count": metadata["basin_count"],
    }
    seed_metric_rows = [
        _baseline_metrics(model_name, str(seed), period, seed_arrays)
        for seed, _, seed_arrays in loaded
    ]
    return registry_row, arrays, seed_metric_rows


def _write_alignment_report(
    cache_dir: Path,
    period: str,
    seeds: list[int],
    metadata_by_model: dict[str, dict[str, Any]],
    generated_paths: list[Path],
) -> None:
    lines = [
        "# dMG-Aligned Epoch20 Ensemble Alignment Report",
        "",
        f"- Period: `{period}`",
        f"- Seeds: `{', '.join(str(seed) for seed in seeds)}`",
        "",
        "## Generated Ensemble Caches",
        "",
    ]
    for path in generated_paths:
        lines.append(f"- `{_relative(path)}`")
    lines.extend(["", "## Alignment Checks", ""])
    for model_name, metadata in metadata_by_model.items():
        stats = metadata["observed_target_alignment_stats"]
        counts = metadata["prediction_finite_counts"]
        lines.extend(
            [
                f"### {model_name}",
                "",
                "- `basin_id`, `date`, and `sample_index_within_basin` matched exactly across seeds.",
                "- `finite_observed` matched exactly across seeds.",
                f"- Observed max abs diff: `{stats['max_abs_diff']}`",
                f"- Observed p95 abs diff: `{stats['p95_abs_diff']}`",
                f"- Observed tolerance: `{stats['observed_tolerance']}`",
                f"- Ensemble finite predictions: `{counts['ensemble_finite_prediction_count']}`",
                f"- Ensemble nonfinite predictions: `{counts['ensemble_nonfinite_prediction_count']}`",
                "",
            ]
        )
    (cache_dir / "ensemble_alignment_report.md").write_text("\n".join(lines), encoding="utf-8")


def _write_baseline_summary(cache_dir: Path, metrics_rows: list[dict[str, Any]]) -> None:
    lines = [
        "# dMG-Aligned Epoch20 Baseline Summary",
        "",
        "Metrics are computed against the dMG-aligned observed target in each cache.",
        "",
        "| model | seed | NSE | KGE | MAE | RMSE | bias | median basin NSE | median basin KGE | median basin MAE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metrics_rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["model_name"]),
                    str(row["seed"]),
                    f"{float(row['aggregate_nse']):.6f}",
                    f"{float(row['aggregate_kge']):.6f}",
                    f"{float(row['aggregate_mae']):.6f}",
                    f"{float(row['aggregate_rmse']):.6f}",
                    f"{float(row['aggregate_bias']):.6f}",
                    f"{float(row['median_per_basin_nse']):.6f}",
                    f"{float(row['median_per_basin_kge']):.6f}",
                    f"{float(row['median_per_basin_mae']):.6f}",
                ]
            )
            + " |"
        )
    (cache_dir / "baseline_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build(args: argparse.Namespace) -> int:
    cache_dir = args.cache_dir.resolve()
    registry_rows: list[dict[str, Any]] = []
    metrics_rows: list[dict[str, Any]] = []
    metadata_by_model: dict[str, dict[str, Any]] = {}
    generated_paths: list[Path] = []
    for model_name, ensemble_name in MODEL_FAMILIES.items():
        registry_row, ensemble_arrays, seed_metric_rows = _build_ensemble_for_model(
            cache_dir,
            args.period,
            model_name,
            ensemble_name,
            args.seeds,
        )
        registry_rows.append(registry_row)
        ensemble_npz, ensemble_json = _ensemble_cache_paths(cache_dir, args.period, ensemble_name)
        generated_paths.extend([ensemble_npz, ensemble_json])
        with ensemble_json.open("r", encoding="utf-8") as fp:
            metadata_by_model[ensemble_name] = json.load(fp)
        metrics_rows.extend(seed_metric_rows)
        metrics_rows.append(_baseline_metrics(ensemble_name, "ensemble", args.period, ensemble_arrays))
    metrics_rows.sort(key=lambda row: (str(row["model_name"]), str(row["seed"])))
    _upsert_registry(cache_dir / "cache_registry.csv", registry_rows)
    _write_csv(cache_dir / "baseline_metrics_by_seed_and_ensemble.csv", metrics_rows)
    _write_alignment_report(cache_dir, args.period, args.seeds, metadata_by_model, generated_paths)
    _write_baseline_summary(cache_dir, metrics_rows)
    print(f"updated cache registry: {_relative(cache_dir / 'cache_registry.csv')}")
    print(f"wrote baseline metrics: {_relative(cache_dir / 'baseline_metrics_by_seed_and_ensemble.csv')}")
    print(f"wrote alignment report: {_relative(cache_dir / 'ensemble_alignment_report.md')}")
    print(f"wrote baseline summary: {_relative(cache_dir / 'baseline_summary.md')}")
    print("")
    print("baseline metrics:")
    print(
        "model_name,seed,aggregate_nse,aggregate_kge,aggregate_mae,aggregate_rmse,"
        "aggregate_bias,median_per_basin_nse,median_per_basin_kge,median_per_basin_mae"
    )
    for row in metrics_rows:
        print(
            f"{row['model_name']},{row['seed']},"
            f"{float(row['aggregate_nse']):.6f},{float(row['aggregate_kge']):.6f},"
            f"{float(row['aggregate_mae']):.6f},{float(row['aggregate_rmse']):.6f},"
            f"{float(row['aggregate_bias']):.6f},{float(row['median_per_basin_nse']):.6f},"
            f"{float(row['median_per_basin_kge']):.6f},{float(row['median_per_basin_mae']):.6f}"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--period", default=DEFAULT_PERIOD)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    args = parser.parse_args()
    return build(args)


if __name__ == "__main__":
    raise SystemExit(main())
