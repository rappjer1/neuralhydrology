"""Evaluate dHBV-on-NeuralHydrology-target baseline skill.

This compares the aligned dHBV cache with the existing LSTM ensemble caches on
the exact same basin/date rows. It does not run perturbations.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DHBV_CACHE = (
    ROOT
    / "experiments"
    / "results"
    / "rating_curve_uncertainty"
    / "prediction_cache_dhbv_on_nh_target"
    / "test_overlap_dhbv__dhbv_pretrained_on_nh_target__seedpretrained.npz"
)
DEFAULT_DHBV_METADATA = (
    ROOT
    / "experiments"
    / "results"
    / "rating_curve_uncertainty"
    / "prediction_cache_dhbv_on_nh_target"
    / "test_overlap_dhbv__dhbv_pretrained_on_nh_target__seedpretrained.json"
)
DEFAULT_MAIN_CACHE = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "prediction_cache"
DEFAULT_OUTPUT_DIR = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "full_eval_dhbv_on_nh_target"
DEFAULT_PERIOD = "test_overlap_dhbv"
MODEL_SPECS = {
    "dhbv_pretrained_on_nh_target": {
        "family": "deterministic",
        "seed": "pretrained",
        "cache": DEFAULT_DHBV_CACHE,
        "metadata": DEFAULT_DHBV_METADATA,
    },
    "standard_cudalstm_ensemble": {
        "family": "deterministic",
        "seed": "ensemble",
        "cache": DEFAULT_MAIN_CACHE / "test__standard_cudalstm_ensemble__seedensemble.npz",
        "metadata": DEFAULT_MAIN_CACHE / "test__standard_cudalstm_ensemble__seedensemble.json",
    },
    "classicallstm_ensemble": {
        "family": "quantile",
        "seed": "ensemble",
        "cache": DEFAULT_MAIN_CACHE / "test__classicallstm_ensemble__seedensemble.npz",
        "metadata": DEFAULT_MAIN_CACHE / "test__classicallstm_ensemble__seedensemble.json",
    },
}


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


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                columns.append(key)
                seen.add(key)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    os.replace(tmp_path, path)


def _row_keys(arrays: dict[str, np.ndarray]) -> np.ndarray:
    return np.char.add(np.char.add(arrays["basin_id"].astype(str), "|"), arrays["date"].astype(str))


def _source_index(arrays: dict[str, np.ndarray]) -> dict[str, int]:
    keys = _row_keys(arrays)
    if len(np.unique(keys)) != keys.size:
        raise ValueError("Source cache contains duplicate basin/date keys")
    return {str(key): int(idx) for idx, key in enumerate(keys)}


def _take_rows(source: dict[str, np.ndarray], wanted_keys: np.ndarray) -> np.ndarray:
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
        raise KeyError(f"Missing {len(missing)} overlap rows; examples={missing[:5]}")
    return positions


def _metrics(observed: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    obs = np.asarray(observed, dtype=np.float64)
    pred = np.asarray(predicted, dtype=np.float64)
    valid = np.isfinite(obs) & np.isfinite(pred)
    obs = obs[valid]
    pred = pred[valid]
    if obs.size < 2:
        return {"sample_count": int(obs.size), "nse": math.nan, "kge": math.nan, "mae": math.nan, "rmse": math.nan, "bias": math.nan}
    error = pred - obs
    denom = float(np.sum((obs - np.mean(obs)) ** 2))
    nse = math.nan if denom == 0 else 1.0 - float(np.sum(error**2)) / denom
    corr = float(np.corrcoef(obs, pred)[0, 1]) if np.std(obs) > 0 and np.std(pred) > 0 else math.nan
    alpha = math.nan if np.std(obs) == 0 else float(np.std(pred) / np.std(obs))
    beta = math.nan if np.mean(obs) == 0 else float(np.mean(pred) / np.mean(obs))
    kge = 1.0 - float(np.sqrt((corr - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))
    return {
        "sample_count": int(obs.size),
        "nse": float(nse),
        "kge": float(kge),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": float(np.mean(error)),
    }


def _prediction(arrays: dict[str, np.ndarray]) -> np.ndarray:
    if "qsim_mm_d" in arrays:
        return np.asarray(arrays["qsim_mm_d"], dtype=np.float64)
    return np.asarray(arrays["q050"], dtype=np.float64)


def _model_arrays(spec: dict[str, Any], wanted_keys: np.ndarray | None = None) -> dict[str, np.ndarray]:
    arrays = _load_npz(Path(spec["cache"]))
    if wanted_keys is None:
        return arrays
    positions = _take_rows(arrays, wanted_keys)
    return {name: value[positions] for name, value in arrays.items()}


def _per_basin_metrics(arrays: dict[str, np.ndarray]) -> tuple[list[dict[str, Any]], float]:
    observed = np.asarray(arrays["observed_q_mm_d"], dtype=np.float64)
    predicted = _prediction(arrays)
    basin_ids = arrays["basin_id"].astype(str)
    rows: list[dict[str, Any]] = []
    peak_errors: list[float] = []
    for basin in sorted(set(basin_ids)):
        mask = basin_ids == basin
        obs = observed[mask]
        pred = predicted[mask]
        metrics = _metrics(obs, pred)
        valid = np.isfinite(obs) & np.isfinite(pred)
        if np.any(valid):
            valid_positions = np.where(valid)[0]
            peak_position = int(valid_positions[int(np.argmax(obs[valid]))])
            peak_error = float(abs(pred[peak_position] - obs[peak_position]))
            p99 = float(np.percentile(obs[valid], 99.0))
        else:
            peak_error = math.nan
            p99 = math.nan
        peak_errors.append(peak_error)
        rows.append(
            {
                "basin_id": basin,
                "sample_count": metrics["sample_count"],
                "nse": metrics["nse"],
                "kge": metrics["kge"],
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "bias": metrics["bias"],
                "basin_p99_threshold": p99,
                "basin_p99_peak_qsim_abs_error": peak_error,
            }
        )
    return rows, float(np.nanmedian(peak_errors))


def _target_agreement(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    ref = np.asarray(reference, dtype=np.float64)
    cand = np.asarray(candidate, dtype=np.float64)
    valid = np.isfinite(ref) & np.isfinite(cand)
    diff = np.abs(ref[valid] - cand[valid])
    return {
        "target_median_abs_diff_vs_dhbv_aligned": float(np.median(diff)) if diff.size else math.nan,
        "target_max_abs_diff_vs_dhbv_aligned": float(np.max(diff)) if diff.size else math.nan,
    }


def _summarize_model(model_name: str, spec: dict[str, Any], arrays: dict[str, np.ndarray], reference_observed: np.ndarray) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    observed = np.asarray(arrays["observed_q_mm_d"], dtype=np.float64)
    predicted = _prediction(arrays)
    aggregate = _metrics(observed, predicted)
    per_basin, peak_error = _per_basin_metrics(arrays)
    summary = {
        "period": DEFAULT_PERIOD,
        "model": model_name,
        "seed": spec["seed"],
        "model_family": spec["family"],
        "sample_count": aggregate["sample_count"],
        "basin_count": int(len(set(arrays["basin_id"].astype(str)))),
        "aggregate_nse": aggregate["nse"],
        "aggregate_kge": aggregate["kge"],
        "aggregate_mae": aggregate["mae"],
        "aggregate_rmse": aggregate["rmse"],
        "aggregate_bias": aggregate["bias"],
        "median_per_basin_nse": float(np.nanmedian([row["nse"] for row in per_basin])),
        "median_per_basin_kge": float(np.nanmedian([row["kge"] for row in per_basin])),
        "median_per_basin_mae": float(np.nanmedian([row["mae"] for row in per_basin])),
        "basin_p99_peak_qsim_abs_error_median": peak_error,
    }
    summary.update(_target_agreement(reference_observed, observed))
    return summary, [{**row, "period": DEFAULT_PERIOD, "model": model_name, "seed": spec["seed"]} for row in per_basin]


def _write_summary(path: Path, rows: list[dict[str, Any]], dhbv_metadata: dict[str, Any]) -> None:
    best_nse = max(rows, key=lambda row: float(row["aggregate_nse"]))
    dhbv = next(row for row in rows if row["model"] == "dhbv_pretrained_on_nh_target")
    plausible = bool(float(dhbv["aggregate_nse"]) > 0.0 and float(dhbv["median_per_basin_nse"]) > 0.0)
    lines = [
        "# dHBV On NeuralHydrology Target Baseline",
        "",
        "## Scope",
        "",
        "Pretrained dHBV predictions are evaluated against the exact NeuralHydrology observed target rows by basin/date.",
        "This remains an external-preprocessing comparison because dHBV forcings/preprocessing differ from the NeuralHydrology LSTM workflow.",
        "",
        "## Cache",
        "",
        f"- dHBV cache source: `{dhbv_metadata.get('source_dhbv_prediction_export', '')}`",
        f"- NH target source: `{dhbv_metadata.get('source_nh_target_cache', '')}`",
        f"- Sample count: `{dhbv.get('sample_count', '')}`",
        f"- Basin count: `{dhbv.get('basin_count', '')}`",
        "",
        "## Metrics",
        "",
        "| model | NSE | KGE | MAE | RMSE | bias | median basin NSE | median basin MAE | peak abs error median | target max abs diff |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['aggregate_nse']:.6f} | {row['aggregate_kge']:.6f} | "
            f"{row['aggregate_mae']:.6f} | {row['aggregate_rmse']:.6f} | {row['aggregate_bias']:.6f} | "
            f"{row['median_per_basin_nse']:.6f} | {row['median_per_basin_mae']:.6f} | "
            f"{row['basin_p99_peak_qsim_abs_error_median']:.6f} | {row['target_max_abs_diff_vs_dhbv_aligned']:.6g} |"
        )
    lines.extend(
        [
            "",
            "## Decision Gate",
            "",
            f"- Best aggregate NSE model: `{best_nse['model']}`",
            f"- dHBV aggregate NSE > 0 and median basin NSE > 0: `{plausible}`",
            "- Perturbation evaluation should only proceed if this dHBV baseline is scientifically plausible.",
        ]
    )
    if plausible:
        lines.append("- Decision: dHBV-on-NH-target baseline is numerically plausible enough for a diagnostic perturbation run.")
    else:
        lines.append("- Decision: dHBV-on-NH-target baseline is not plausible enough; stop before perturbation evaluation.")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def evaluate(args: argparse.Namespace) -> int:
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    dhbv_spec = MODEL_SPECS["dhbv_pretrained_on_nh_target"]
    dhbv_spec["cache"] = args.dhbv_cache
    dhbv_spec["metadata"] = args.dhbv_metadata
    dhbv_arrays = _model_arrays(dhbv_spec)
    wanted_keys = _row_keys(dhbv_arrays)
    reference_observed = np.asarray(dhbv_arrays["observed_q_mm_d"], dtype=np.float64)
    rows: list[dict[str, Any]] = []
    per_basin_rows: list[dict[str, Any]] = []
    for model_name, spec in MODEL_SPECS.items():
        arrays = dhbv_arrays if model_name == "dhbv_pretrained_on_nh_target" else _model_arrays(spec, wanted_keys)
        summary, per_basin = _summarize_model(model_name, spec, arrays, reference_observed)
        rows.append(summary)
        per_basin_rows.extend(per_basin)
    _write_csv(output_dir / "dhbv_on_nh_target_baseline_metrics.csv", rows)
    _write_csv(output_dir / "dhbv_on_nh_target_per_basin_metrics.csv", per_basin_rows)
    dhbv_metadata = _read_json(args.dhbv_metadata) if args.dhbv_metadata.exists() else {}
    _write_summary(output_dir / "dhbv_on_nh_target_summary.md", rows, dhbv_metadata)
    dhbv = next(row for row in rows if row["model"] == "dhbv_pretrained_on_nh_target")
    print(
        "dHBV-on-NH-target baseline: "
        f"NSE={dhbv['aggregate_nse']:.6g} KGE={dhbv['aggregate_kge']:.6g} "
        f"MAE={dhbv['aggregate_mae']:.6g} median_basin_NSE={dhbv['median_per_basin_nse']:.6g}"
    )
    print(f"wrote baseline summary: {_relative(output_dir / 'dhbv_on_nh_target_summary.md')}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dhbv-cache", type=Path, default=DEFAULT_DHBV_CACHE)
    parser.add_argument("--dhbv-metadata", type=Path, default=DEFAULT_DHBV_METADATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    try:
        return evaluate(args)
    except Exception as exc:
        print(f"evaluate_dhbv_on_nh_target_baseline failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
