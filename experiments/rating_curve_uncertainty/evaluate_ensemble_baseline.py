from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from build_prediction_cache import DEFAULT_CACHE_DIR
from evaluate_observation_uncertainty import _event_summary, _overall_metrics, _per_basin_metrics
from evaluate_observation_uncertainty_from_cache import (
    _build_target_cache,
    _canonical_cache_row,
    _event_metrics_from_target_cache,
    _load_cached_run,
    _load_target_cache,
    _read_cache_registry,
    _target_cache_exists,
    _write_csv_atomic,
)


DEFAULT_OUTPUT_DIR = Path("experiments/results/rating_curve_uncertainty")
DEFAULT_TARGET_CACHE_OUTPUT_DIR = Path("experiments/results/rating_curve_uncertainty/full_eval_ensemble")
DEFAULT_MODELS = [
    "standard_cudalstm",
    "classicallstm",
    "standard_cudalstm_ensemble",
    "classicallstm_ensemble",
]
DEFAULT_PERIODS = ["validation", "test"]
DEFAULT_SEEDS = [111, 222, 333]


def _seed_selected(seed: Any, seeds: list[int]) -> bool:
    if str(seed) == "ensemble":
        return True
    try:
        return int(seed) in seeds
    except (TypeError, ValueError):
        return False


def _format_value(value: Any, digits: int = 3) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(numeric):
        return ""
    return f"{numeric:.{digits}f}"


def _event_prefix_rows(event_summary_rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not event_summary_rows:
        return {}
    selected = None
    for row in event_summary_rows:
        if str(row.get("threshold_type")) == "basin_p99":
            selected = row
            break
    if selected is None:
        selected = event_summary_rows[0]
    mapping = {
        "event_count": "event_count",
        "event_basin_count": "basin_count",
        "event_q50_abs_error_at_peak_mean": "q50_abs_error_at_peak_mean",
        "event_q95_upper_miss_rate": "q95_upper_miss_mean",
        "event_q05_q95_coverage": "q05_q95_coverage_mean",
        "event_pinball_q095_mean": "event_pinball_q095_mean",
    }
    return {out_key: selected.get(in_key, math.nan) for out_key, in_key in mapping.items()}


def _target_caches(args: argparse.Namespace, rows: list[dict[str, Any]]) -> dict[str, Any]:
    caches = {}
    for period in sorted({str(row["period"]) for row in rows}):
        if not _target_cache_exists(args.target_cache_output_dir, period, "original", 0):
            canonical_row = _canonical_cache_row(rows, period)
            _build_target_cache(
                canonical_row,
                "original",
                {"kind": "original"},
                0,
                {},
                args.target_cache_output_dir,
                overwrite=False,
            )
        caches[period] = _load_target_cache(args.target_cache_output_dir, period, "original", 0)
    return caches


def _baseline_row(row: dict[str, Any], target_cache: Any, include_per_basin_medians: bool) -> dict[str, Any]:
    run = _load_cached_run(row)
    target = np.asarray(target_cache.target, dtype=np.float64)
    per_basin_rows = _per_basin_metrics(run, target, "original", 0) if include_per_basin_medians else []
    overall_row, _ = _overall_metrics(run, target, per_basin_rows, "original", 0)
    event_rows = _event_metrics_from_target_cache(run, target_cache)
    event_summary_rows = _event_summary(event_rows)
    overall_row.update(_event_prefix_rows(event_summary_rows))
    overall_row["cache_file"] = row["cache_file"]
    overall_row["metadata_file"] = row["metadata_file"]
    return overall_row


def _selected_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows = []
    for row in _read_cache_registry(args.cache_dir):
        if str(row["period"]) not in args.periods:
            continue
        if str(row["model_name"]) not in args.models:
            continue
        if not _seed_selected(row["seed"], args.seeds):
            continue
        rows.append(row)
    rows.sort(key=lambda row: (str(row["period"]), str(row["model_name"]), str(row["seed"])))
    return rows


def _write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    lines = [
        "# Ensemble Baseline Metrics",
        "",
        "Metrics are computed against the original cached observations. Ensemble predictions are seed means.",
        "",
        "| period | model | seed | q50 NSE | q50 MAE | mean pinball | q05-q95 coverage | q95 upper miss | q95 event pinball | peak q50 error |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in df.iterrows():
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row.get("period", "")),
                    str(row.get("model", "")),
                    str(row.get("seed", "")),
                    _format_value(row.get("q50_nse")),
                    _format_value(row.get("q50_mae")),
                    _format_value(row.get("mean_pinball")),
                    _format_value(row.get("q05_q95_coverage")),
                    _format_value(row.get("q95_upper_miss_rate")),
                    _format_value(row.get("event_pinball_q095_mean")),
                    _format_value(row.get("event_q50_abs_error_at_peak_mean")),
                ]
            )
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--target-cache-output-dir", type=Path, default=DEFAULT_TARGET_CACHE_OUTPUT_DIR)
    parser.add_argument("--periods", nargs="+", default=DEFAULT_PERIODS, choices=DEFAULT_PERIODS)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--include-per-basin-medians", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected = _selected_rows(args)
    if not selected:
        raise ValueError("No cache rows matched the requested baseline selection.")
    target_caches = _target_caches(args, selected)
    rows = [
        _baseline_row(row, target_caches[str(row["period"])], args.include_per_basin_medians)
        for row in selected
    ]
    metrics_path = args.output_dir / "ensemble_baseline_metrics.csv"
    summary_path = args.output_dir / "ensemble_baseline_summary.md"
    _write_csv_atomic(metrics_path, rows)
    _write_summary(summary_path, rows)
    print(f"wrote baseline metrics: {metrics_path}", flush=True)
    print(f"wrote baseline summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
