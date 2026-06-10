"""Evaluate dMG-aligned LSTM and dHBV baselines on exact shared rows."""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE_DIR = ROOT / "experiments" / "results" / "dmg_aligned_benchmark" / "full_seed111"
SOURCES = {
    "dmg_lstm": "dmg_lstm_full_seed111_predictions.npz",
    "dhbv": "dhbv_full_seed111_predictions.npz",
}


def _load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as loaded:
        return {name: np.asarray(loaded[name]) for name in loaded.files}


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    columns: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                columns.append(key)
                seen.add(key)
    tmp = path.with_suffix(path.suffix + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tmp.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def _metrics(obs: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    valid = np.isfinite(obs) & np.isfinite(pred)
    obs = obs[valid].astype(np.float64)
    pred = pred[valid].astype(np.float64)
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


def _rows_match(left: dict[str, np.ndarray], right: dict[str, np.ndarray]) -> bool:
    return bool(
        np.array_equal(left["basin_id"].astype(str), right["basin_id"].astype(str))
        and np.array_equal(left["date"].astype(str), right["date"].astype(str))
        and np.array_equal(left["sample_index_within_basin"], right["sample_index_within_basin"])
    )


def _summarize(model: str, arrays: dict[str, np.ndarray]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    obs = arrays["observed_q_mm_d"].astype(np.float64)
    pred = arrays["qsim_mm_d"].astype(np.float64)
    basin_ids = arrays["basin_id"].astype(str)
    aggregate = _metrics(obs, pred)
    per_basin: list[dict[str, Any]] = []
    peak_errors: list[float] = []
    for basin in sorted(set(basin_ids)):
        mask = basin_ids == basin
        m = _metrics(obs[mask], pred[mask])
        valid = np.isfinite(obs[mask]) & np.isfinite(pred[mask])
        if np.any(valid):
            o = obs[mask][valid]
            p = pred[mask][valid]
            peak_error = float(abs(p[int(np.argmax(o))] - o[int(np.argmax(o))]))
        else:
            peak_error = math.nan
        peak_errors.append(peak_error)
        per_basin.append({"model": model, "basin_id": basin, **m, "basin_p99_peak_qsim_abs_error": peak_error})
    return (
        {
            "model": model,
            "sample_count": aggregate["sample_count"],
            "basin_count": int(len(set(basin_ids))),
            "aggregate_nse": aggregate["nse"],
            "aggregate_kge": aggregate["kge"],
            "aggregate_mae": aggregate["mae"],
            "aggregate_rmse": aggregate["rmse"],
            "aggregate_bias": aggregate["bias"],
            "median_per_basin_nse": float(np.nanmedian([row["nse"] for row in per_basin])),
            "median_per_basin_kge": float(np.nanmedian([row["kge"] for row in per_basin])),
            "median_per_basin_mae": float(np.nanmedian([row["mae"] for row in per_basin])),
            "basin_p99_peak_qsim_abs_error_median": float(np.nanmedian(peak_errors)),
        },
        per_basin,
    )


def evaluate(args: argparse.Namespace) -> int:
    loaded = {model: _load(args.source_dir / file_name) for model, file_name in SOURCES.items()}
    if not _rows_match(loaded["dmg_lstm"], loaded["dhbv"]):
        raise ValueError("dMG LSTM and dHBV prediction rows do not match")
    obs_diff = np.abs(loaded["dmg_lstm"]["observed_q_mm_d"] - loaded["dhbv"]["observed_q_mm_d"])
    if not np.allclose(obs_diff, 0.0, atol=1e-8, equal_nan=True):
        raise ValueError(f"Observed targets do not match; max diff={float(np.nanmax(obs_diff))}")
    summary_rows: list[dict[str, Any]] = []
    per_basin_rows: list[dict[str, Any]] = []
    for model, arrays in loaded.items():
        summary, per_basin = _summarize(model, arrays)
        summary_rows.append(summary)
        per_basin_rows.extend(per_basin)
    _write_csv(args.source_dir / "dmg_aligned_baseline_metrics.csv", summary_rows)
    _write_csv(args.source_dir / "dmg_aligned_per_basin_metrics.csv", per_basin_rows)
    lines = [
        "# dMG-Aligned Baseline Summary",
        "",
        f"- Observed target max abs diff: `{float(np.nanmax(obs_diff))}`",
        f"- Row count: `{loaded['dmg_lstm']['basin_id'].shape[0]}`",
        "",
    ]
    for row in summary_rows:
        lines.append(
            f"- `{row['model']}`: NSE={row['aggregate_nse']:.6g}, KGE={row['aggregate_kge']:.6g}, "
            f"MAE={row['aggregate_mae']:.6g}, RMSE={row['aggregate_rmse']:.6g}, "
            f"median basin NSE={row['median_per_basin_nse']:.6g}"
        )
    lines.append("")
    (args.source_dir / "dmg_aligned_baseline_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {args.source_dir / 'dmg_aligned_baseline_summary.md'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    args = parser.parse_args()
    return evaluate(args)


if __name__ == "__main__":
    raise SystemExit(main())
