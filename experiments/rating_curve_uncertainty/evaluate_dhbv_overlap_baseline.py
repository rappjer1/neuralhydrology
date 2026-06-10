"""Evaluate baseline skill on the dHBV/LSTM overlap prediction cache."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_DIR = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "prediction_cache_dhbv_overlap"
DEFAULT_OUTPUT_DIR = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "full_eval_dhbv_overlap"
DEFAULT_FIGURE_DIR = ROOT / "experiments" / "figures" / "rating_curve_uncertainty" / "full_eval_dhbv_overlap"
DEFAULT_PERIOD = "test_overlap_dhbv"


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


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


def _finite(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    return array[np.isfinite(array)]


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


def _quantile_column(quantile: float) -> str:
    return f"q{quantile:.2f}".replace(".", "")


def _pinball(predictions: np.ndarray, observed: np.ndarray, quantiles: list[float]) -> np.ndarray:
    obs = np.asarray(observed, dtype=np.float64)[:, None]
    pred = np.asarray(predictions, dtype=np.float64)
    q = np.asarray(quantiles, dtype=np.float64)[None, :]
    error = obs - pred
    return np.maximum(q * error, (q - 1.0) * error)


def _coverage(predictions: np.ndarray, observed: np.ndarray, quantiles: list[float], lower: float, upper: float) -> float:
    try:
        lower_idx = quantiles.index(lower)
        upper_idx = quantiles.index(upper)
    except ValueError:
        return math.nan
    obs = np.asarray(observed, dtype=np.float64)
    lo = predictions[:, lower_idx]
    hi = predictions[:, upper_idx]
    valid = np.isfinite(obs) & np.isfinite(lo) & np.isfinite(hi)
    return float(np.mean((obs[valid] >= lo[valid]) & (obs[valid] <= hi[valid]))) if np.any(valid) else math.nan


def _upper_miss(predictions: np.ndarray, observed: np.ndarray, quantiles: list[float], upper: float) -> float:
    try:
        upper_idx = quantiles.index(upper)
    except ValueError:
        return math.nan
    obs = np.asarray(observed, dtype=np.float64)
    hi = predictions[:, upper_idx]
    valid = np.isfinite(obs) & np.isfinite(hi)
    return float(np.mean(obs[valid] > hi[valid])) if np.any(valid) else math.nan


def _model_predictions(arrays: dict[str, np.ndarray], metadata: dict[str, Any]) -> tuple[np.ndarray, list[float]]:
    quantiles = [float(value) for value in metadata["quantiles"]]
    if metadata["model_family"] == "deterministic":
        return np.asarray(arrays["qsim_mm_d"], dtype=np.float64)[:, None], [0.5]
    columns = [np.asarray(arrays[_quantile_column(quantile)], dtype=np.float64) for quantile in quantiles]
    return np.stack(columns, axis=1), quantiles


def _per_basin_rows(arrays: dict[str, np.ndarray], metadata: dict[str, Any]) -> list[dict[str, Any]]:
    observed = np.asarray(arrays["observed_q_mm_d"], dtype=np.float64)
    predictions, quantiles = _model_predictions(arrays, metadata)
    basin_ids = arrays["basin_id"].astype(str)
    q50_idx = quantiles.index(0.5) if 0.5 in quantiles else 0
    rows = []
    for basin in sorted(set(basin_ids)):
        mask = basin_ids == basin
        obs = observed[mask]
        pred = predictions[mask, :]
        q50 = pred[:, q50_idx]
        metrics = _metrics(obs, q50)
        finite = np.isfinite(obs) & np.isfinite(q50)
        if np.any(finite):
            peak_idx = int(np.argmax(obs[finite]))
            finite_positions = np.where(finite)[0]
            row_peak_idx = int(finite_positions[peak_idx])
            peak_error = float(abs(q50[row_peak_idx] - obs[row_peak_idx]))
            threshold = float(np.percentile(obs[finite], 99.0))
        else:
            peak_error = math.nan
            threshold = math.nan
        rows.append(
            {
                "basin_id": basin,
                **metrics,
                "basin_p99_threshold": threshold,
                "basin_p99_peak_q50_abs_error": peak_error,
            }
        )
    return rows


def _summary_for_model(row: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    metadata = _read_json(Path(row["metadata_file"]))
    arrays = _load_npz(Path(row["cache_file"]))
    observed = np.asarray(arrays["observed_q_mm_d"], dtype=np.float64)
    predictions, quantiles = _model_predictions(arrays, metadata)
    q50_idx = quantiles.index(0.5) if 0.5 in quantiles else 0
    q50 = predictions[:, q50_idx]
    per_basin = _per_basin_rows(arrays, metadata)
    aggregate = _metrics(observed, q50)
    result: dict[str, Any] = {
        "period": row["period"],
        "model": row["model_name"],
        "seed": row["seed"],
        "run_label": f"{row['model_name']}_seed{row['seed']}",
        "model_family": row["model_family"],
        "sample_count": aggregate["sample_count"],
        "basin_count": int(row["basin_count"]),
        "aggregate_nse": aggregate["nse"],
        "aggregate_kge": aggregate["kge"],
        "aggregate_mae": aggregate["mae"],
        "aggregate_rmse": aggregate["rmse"],
        "aggregate_bias": aggregate["bias"],
        "median_per_basin_nse": float(np.nanmedian([item["nse"] for item in per_basin])),
        "median_per_basin_kge": float(np.nanmedian([item["kge"] for item in per_basin])),
        "median_per_basin_mae": float(np.nanmedian([item["mae"] for item in per_basin])),
        "basin_p99_peak_q50_abs_error_median": float(np.nanmedian([item["basin_p99_peak_q50_abs_error"] for item in per_basin])),
    }
    if row["model_family"] == "quantile":
        losses = _pinball(predictions, observed, quantiles)
        result["mean_pinball"] = float(np.nanmean(np.mean(losses, axis=1)))
        result["q05_q95_coverage"] = _coverage(predictions, observed, quantiles, 0.05, 0.95)
        result["q95_upper_miss"] = _upper_miss(predictions, observed, quantiles, 0.95)
        q95_idx = quantiles.index(0.95) if 0.95 in quantiles else None
        if q95_idx is not None:
            event_mask = observed >= np.nanpercentile(observed, 95.0)
            result["q95_event_pinball"] = float(np.nanmean(losses[event_mask, q95_idx])) if np.any(event_mask) else math.nan
    return result, [{**item, "period": row["period"], "model": row["model_name"], "seed": row["seed"]} for item in per_basin]


def _cdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.sort(_finite(values))
    if x.size == 0:
        return x, x
    return x, np.arange(1, x.size + 1) / x.size


def _save(fig: plt.Figure, path_stem: Path) -> None:
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path_stem.with_suffix(".png"), dpi=200)
    fig.savefig(path_stem.with_suffix(".pdf"))
    plt.close(fig)


def _write_plots(summary_rows: list[dict[str, Any]], per_basin_rows: list[dict[str, Any]], figure_dir: Path) -> None:
    per_basin = pd.DataFrame(per_basin_rows)
    if not per_basin.empty:
        fig, ax = plt.subplots(figsize=(7.4, 4.8))
        for model, group in per_basin.groupby("model"):
            x, y = _cdf(pd.to_numeric(group["nse"], errors="coerce").to_numpy(dtype=np.float64))
            if x.size:
                ax.plot(x, y, label=model, linewidth=1.8)
        ax.set_title("Overlap per-basin NSE CDF")
        ax.set_xlabel("NSE")
        ax.set_ylabel("Empirical CDF")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
        _save(fig, figure_dir / "overlap_cdf_nse_lstm_vs_dhbv")

        fig, ax = plt.subplots(figsize=(7.4, 4.8))
        for model, group in per_basin.groupby("model"):
            x, y = _cdf(pd.to_numeric(group["basin_p99_peak_q50_abs_error"], errors="coerce").to_numpy(dtype=np.float64))
            if x.size:
                ax.plot(x, y, label=model, linewidth=1.8)
        ax.set_title("Overlap basin peak absolute error CDF")
        ax.set_xlabel("Basin peak abs error (mm/day)")
        ax.set_ylabel("Empirical CDF")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
        _save(fig, figure_dir / "overlap_event_peak_error_shift_lstm_vs_dhbv")

    summary = pd.DataFrame(summary_rows)
    if not summary.empty:
        metrics = ["aggregate_nse", "aggregate_kge", "aggregate_mae", "aggregate_rmse"]
        x = np.arange(len(metrics))
        width = 0.24
        fig, ax = plt.subplots(figsize=(8.0, 4.8))
        for idx, row in enumerate(summary.itertuples()):
            values = [float(getattr(row, metric)) for metric in metrics]
            ax.bar(x + (idx - 1) * width, values, width=width, label=row.model)
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, rotation=20, ha="right")
        ax.set_title("Overlap aggregate metric summary")
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(fontsize=8)
        _save(fig, figure_dir / "overlap_metric_shift_summary_lstm_vs_dhbv")


def _write_summary(path: Path, rows: list[dict[str, Any]], metadata: dict[str, Any]) -> None:
    best_nse = max(rows, key=lambda row: float(row["aggregate_nse"]))
    best_mae = min(rows, key=lambda row: float(row["aggregate_mae"]))
    lines = [
        "# dHBV Overlap Baseline Summary",
        "",
        f"- Period: `{metadata.get('period', '')}`",
        f"- Basin count: `{metadata.get('basin_count', '')}`",
        f"- Sample count: `{metadata.get('sample_count', '')}`",
        f"- Date range: `{metadata.get('date_start', '')}` to `{metadata.get('date_end', '')}`",
        f"- Strict observed target match: `{metadata.get('strict_observed_target_match', False)}`",
        f"- Best aggregate NSE: `{best_nse['model']}` ({best_nse['aggregate_nse']})",
        f"- Best aggregate MAE: `{best_mae['model']}` ({best_mae['aggregate_mae']})",
        "",
        "## Model Metrics",
        "",
    ]
    for row in rows:
        lines.append(
            f"- `{row['model']}`: NSE={row['aggregate_nse']:.6g}, "
            f"KGE={row['aggregate_kge']:.6g}, MAE={row['aggregate_mae']:.6g}, "
            f"RMSE={row['aggregate_rmse']:.6g}, median basin NSE={row['median_per_basin_nse']:.6g}"
        )
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def evaluate(args: argparse.Namespace) -> int:
    registry = _read_csv(args.cache_dir / "cache_registry.csv")
    rows = [row for row in registry if row["period"] == args.period]
    if not rows:
        raise FileNotFoundError(f"No registry rows for period {args.period} in {args.cache_dir}")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []
    per_basin_rows: list[dict[str, Any]] = []
    for row in rows:
        summary, per_basin = _summary_for_model(row)
        summary_rows.append(summary)
        per_basin_rows.extend(per_basin)
    _write_csv(output_dir / "dhbv_overlap_baseline_metrics.csv", summary_rows)
    _write_csv(output_dir / "dhbv_overlap_per_basin_baseline_metrics.csv", per_basin_rows)
    metadata_path = args.cache_dir / "overlap_build_metadata.json"
    metadata = _read_json(metadata_path) if metadata_path.exists() else {}
    _write_summary(output_dir / "dhbv_overlap_baseline_summary.md", summary_rows, metadata)
    if args.figure_dir:
        _write_plots(summary_rows, per_basin_rows, args.figure_dir.resolve())
    print(f"wrote baseline metrics: {_relative(output_dir / 'dhbv_overlap_baseline_metrics.csv')}")
    print(f"wrote baseline summary: {_relative(output_dir / 'dhbv_overlap_baseline_summary.md')}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURE_DIR)
    parser.add_argument("--period", default=DEFAULT_PERIOD)
    args = parser.parse_args()
    try:
        return evaluate(args)
    except Exception as exc:
        print(f"evaluate_dhbv_overlap_baseline failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
