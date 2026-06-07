import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from diagnostic_plot_utils import (
    MODEL_ORDER,
    PAIR_COMPARISONS,
    QUANTILES,
    append_figure_index,
    collect_runs_from_csv,
    finite_mask,
    get_quantile_indices,
    model_label,
    safe_mean,
    safe_median,
    save_cdf_figure,
    save_paired_cdf_figure,
    write_csv,
)
from audit_extreme_tail_events import _build_events_for_seed, _event_metrics_for_run


EPS = 1e-8


def _kge(observed: np.ndarray, predicted: np.ndarray) -> tuple[float, str]:
    obs_mean = float(np.mean(observed))
    pred_mean = float(np.mean(predicted))
    obs_std = float(np.std(observed))
    pred_std = float(np.std(predicted))
    if abs(obs_mean) <= EPS:
        return math.nan, "near_zero_observed_mean"
    if obs_std <= EPS:
        return math.nan, "near_zero_observed_std"
    if pred_std <= EPS:
        return math.nan, "near_zero_prediction_std"
    corr = float(np.corrcoef(observed, predicted)[0, 1])
    if not math.isfinite(corr):
        return math.nan, "nonfinite_correlation"
    alpha = pred_std / obs_std
    beta = pred_mean / obs_mean
    return float(1.0 - math.sqrt((corr - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2)), ""


def _per_basin_rows(run: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    quantile_indices = get_quantile_indices(run["quantiles"])
    q05_idx = quantile_indices[0.05]
    q10_idx = quantile_indices[0.1]
    q50_idx = quantile_indices[0.5]
    q90_idx = quantile_indices[0.9]
    q95_idx = quantile_indices[0.95]

    valid_all = finite_mask(run)
    for basin_id in sorted({str(value) for value in run["basin_id"]}):
        basin_mask = valid_all & (run["basin_id"].astype(str) == basin_id)
        if not basin_mask.any():
            continue

        observed = run["observed"][basin_mask]
        y_hat = run["y_hat"][basin_mask]
        q50 = y_hat[:, q50_idx]
        errors = q50 - observed
        squared_errors = errors ** 2
        obs_mean = float(np.mean(observed))
        obs_median = float(np.median(observed))
        denominator = float(np.sum((observed - obs_mean) ** 2))
        if denominator <= EPS:
            nse = math.nan
            nse_skip_reason = "near_zero_observed_variance"
        else:
            nse = float(1.0 - np.sum(squared_errors) / denominator)
            nse_skip_reason = ""

        kge, kge_skip_reason = _kge(observed, q50)
        pinball = run["pinball_by_quantile"][basin_mask]
        q05_q95_cov = safe_mean(run["q05_q95_covered_sample"][basin_mask])
        q10_q90_cov = safe_mean(run["q10_q90_covered_sample"][basin_mask])
        q05_q95_width = safe_mean(run["q05_q95_width_sample"][basin_mask])
        q10_q90_width = safe_mean(run["q10_q90_width_sample"][basin_mask])
        if abs(obs_mean) <= EPS:
            norm_q05_q95_width = math.nan
            norm_q10_q90_width = math.nan
        else:
            norm_q05_q95_width = q05_q95_width / obs_mean
            norm_q10_q90_width = q10_q90_width / obs_mean

        crossing = y_hat[:, :-1] > y_hat[:, 1:]
        row = {
            "model": run["model"],
            "seed": run["seed"],
            "basin_id": basin_id,
            "sample_count": int(observed.shape[0]),
            "q50_mae": float(np.mean(np.abs(errors))),
            "q50_rmse": float(math.sqrt(np.mean(squared_errors))),
            "q50_nse": nse,
            "q50_nse_skipped": bool(nse_skip_reason),
            "q50_nse_skip_reason": nse_skip_reason,
            "q50_kge": kge,
            "q50_kge_skipped": bool(kge_skip_reason),
            "q50_kge_skip_reason": kge_skip_reason,
            "observed_mean_flow": obs_mean,
            "observed_median_flow": obs_median,
            "mean_pinball": float(np.mean(pinball)),
            "q05_q95_coverage": q05_q95_cov,
            "q10_q90_coverage": q10_q90_cov,
            "q05_q95_coverage_error": abs(q05_q95_cov - 0.90) if math.isfinite(q05_q95_cov) else math.nan,
            "q10_q90_coverage_error": abs(q10_q90_cov - 0.80) if math.isfinite(q10_q90_cov) else math.nan,
            "q05_q95_width": q05_q95_width,
            "q10_q90_width": q10_q90_width,
            "normalized_q05_q95_width": norm_q05_q95_width,
            "normalized_q10_q90_width": norm_q10_q90_width,
            "crossing_rate": float(np.mean(crossing)) if crossing.size else math.nan,
        }
        for quantile, idx in quantile_indices.items():
            row[f"pinball_q{quantile:g}"] = safe_mean(pinball[:, idx])
        rows.append(row)
    return rows


def _event_rows_from_runs(run_data: list[dict[str, Any]]) -> list[dict[str, Any]]:
    first_by_seed = {}
    for run in run_data:
        first_by_seed.setdefault(run["seed"], run)
    events_by_seed = {
        seed: _build_events_for_seed(run=run,
                                     threshold_types={"basin_p99": 99.0},
                                     min_event_gap=1,
                                     min_event_length=1)
        for seed, run in first_by_seed.items()
    }
    rows = []
    for run in run_data:
        event_lookup = {
            event["event_id"]: event["positions"]
            for event in events_by_seed[run["seed"]]
        }
        for row in _event_metrics_for_run(run, events_by_seed):
            if row["threshold_type"] != "basin_p99":
                continue
            row["q95_upper_miss"] = float(row["observed_peak"] > row["q095_at_peak"])
            output_row = {
                "model": row["model"],
                "seed": row["seed"],
                "basin_id": row["basin_id"],
                "event_id": row["event_id"],
                "threshold_type": row["threshold_type"],
                "event_mean_pinball": row["event_mean_pinball"],
                "peak_q50_abs_error": row["peak_q50_abs_error"],
                "q95_upper_miss": row["q95_upper_miss"],
                "q05_q95_width_at_peak": row["q05_q95_width_at_peak"],
                "q10_q90_width_at_peak": row["q10_q90_width_at_peak"],
                "event_sample_count": row["event_sample_count"],
            }
            positions = event_lookup[row["event_id"]]
            event_pinball = run["pinball_by_quantile"][positions]
            for idx, quantile in enumerate(run["quantiles"]):
                output_row[f"event_pinball_q{quantile:g}"] = safe_mean(event_pinball[:, idx])
            rows.append(output_row)
    return rows


def _paired_per_basin_rows(per_basin_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    index = {
        (int(row["seed"]), str(row["basin_id"]), row["model"]): row
        for row in per_basin_rows
    }
    keys = sorted({(int(row["seed"]), str(row["basin_id"])) for row in per_basin_rows})
    metrics = [
        "mean_pinball",
        "q50_mae",
        "q50_rmse",
        "q50_nse",
        "q50_kge",
        "q05_q95_coverage_error",
        "q10_q90_coverage_error",
        "normalized_q05_q95_width",
        "normalized_q10_q90_width",
    ]
    rows = []
    for seed, basin_id in keys:
        for left_model, right_model in PAIR_COMPARISONS:
            left = index.get((seed, basin_id, left_model))
            right = index.get((seed, basin_id, right_model))
            if left is None or right is None:
                continue
            for metric in metrics:
                left_value = _as_float(left.get(metric))
                right_value = _as_float(right.get(metric))
                if not math.isfinite(left_value) or not math.isfinite(right_value):
                    continue
                rows.append({
                    "level": "basin_seed",
                    "metric": metric,
                    "seed": seed,
                    "basin_id": basin_id,
                    "event_id": "",
                    "left_model": left_model,
                    "right_model": right_model,
                    "value_diff": left_value - right_value,
                })
    return rows


def _paired_event_rows(event_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    index = {
        (int(row["seed"]), str(row["event_id"]), row["model"]): row
        for row in event_rows
    }
    keys = sorted({(int(row["seed"]), str(row["event_id"])) for row in event_rows})
    metrics = [
        "event_mean_pinball",
        "peak_q50_abs_error",
        "q95_upper_miss",
        "q05_q95_width_at_peak",
    ]
    rows = []
    for seed, event_id in keys:
        basin_id = ""
        for left_model, right_model in PAIR_COMPARISONS:
            left = index.get((seed, event_id, left_model))
            right = index.get((seed, event_id, right_model))
            if left is None or right is None:
                continue
            basin_id = left.get("basin_id", basin_id)
            for metric in metrics:
                rows.append({
                    "level": "event",
                    "metric": metric,
                    "seed": seed,
                    "basin_id": basin_id,
                    "event_id": event_id,
                    "left_model": left_model,
                    "right_model": right_model,
                    "value_diff": _as_float(left.get(metric)) - _as_float(right.get(metric)),
                })
    return rows


def _paired_event_quantile_rows(path: Path, models: set[str]) -> list[dict[str, Any]]:
    if not path.exists():
        print(f"event quantile paired CSV missing; skipping q95 paired CDF: {path}")
        return []
    df = pd.read_csv(path)
    rows = []
    for left_model, right_model in PAIR_COMPARISONS:
        subset = df[
            df["level"].eq("event")
            & df["threshold_type"].eq("basin_p99")
            & df["left_model"].eq(left_model)
            & df["right_model"].eq(right_model)
        ]
        if left_model not in models or right_model not in models:
            continue
        for _, row in subset.iterrows():
            for metric in ["event_pinball_q050", "event_pinball_q090", "event_pinball_q095"]:
                column = f"{metric}_diff"
                if column not in subset.columns:
                    continue
                rows.append({
                    "level": "event",
                    "metric": metric,
                    "seed": int(row["seed"]),
                    "basin_id": row.get("basin_id", ""),
                    "event_id": row.get("event_id", ""),
                    "left_model": left_model,
                    "right_model": right_model,
                    "value_diff": float(row[column]),
                })
    return rows


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _median_by_model(rows: list[dict[str, Any]], metric: str) -> dict[str, float]:
    result = {}
    for model in MODEL_ORDER:
        result[model] = safe_median(float(row[metric]) for row in rows
                                    if row["model"] == model and math.isfinite(_as_float(row.get(metric))))
    return result


def _left_better_fraction(rows: list[dict[str, Any]],
                          level: str,
                          metric: str,
                          left_model: str,
                          right_model: str) -> float:
    values = [
        float(row["value_diff"]) for row in rows
        if row["level"] == level
        and row["metric"] == metric
        and row["left_model"] == left_model
        and row["right_model"] == right_model
        and math.isfinite(_as_float(row.get("value_diff")))
    ]
    if not values:
        return math.nan
    return float(np.mean(np.asarray(values) < 0.0))


def _write_outputs(output_dir: Path,
                   per_basin_rows: list[dict[str, Any]],
                   event_rows: list[dict[str, Any]],
                   paired_rows: list[dict[str, Any]]) -> None:
    per_basin_columns = [
        "model", "seed", "basin_id", "sample_count", "q50_mae", "q50_rmse", "q50_nse",
        "q50_nse_skipped", "q50_nse_skip_reason", "q50_kge", "q50_kge_skipped", "q50_kge_skip_reason",
        "observed_mean_flow", "observed_median_flow", "mean_pinball",
        "pinball_q0.05", "pinball_q0.1", "pinball_q0.5", "pinball_q0.9", "pinball_q0.95",
        "q05_q95_coverage", "q10_q90_coverage", "q05_q95_coverage_error", "q10_q90_coverage_error",
        "q05_q95_width", "q10_q90_width", "normalized_q05_q95_width", "normalized_q10_q90_width",
        "crossing_rate",
    ]
    event_columns = [
        "model", "seed", "basin_id", "event_id", "threshold_type", "event_mean_pinball",
        "peak_q50_abs_error", "q95_upper_miss", "q05_q95_width_at_peak", "q10_q90_width_at_peak",
        "event_sample_count", "event_pinball_q0.05", "event_pinball_q0.1", "event_pinball_q0.5",
        "event_pinball_q0.9", "event_pinball_q0.95",
    ]
    paired_columns = ["level", "metric", "seed", "basin_id", "event_id", "left_model", "right_model", "value_diff"]
    write_csv(output_dir / "per_basin_metrics.csv", per_basin_rows, per_basin_columns)
    write_csv(output_dir / "per_event_metrics.csv", event_rows, event_columns)
    write_csv(output_dir / "paired_difference_metrics.csv", paired_rows, paired_columns)


def _make_figures(per_basin_rows: list[dict[str, Any]],
                  event_rows: list[dict[str, Any]],
                  paired_rows: list[dict[str, Any]],
                  output_dir: Path,
                  fig_dir: Path) -> list[dict[str, str]]:
    figures = []
    cdf_specs = [
        ("q50_nse", "Per-Basin q50 NSE", "q50 NSE", "cdf_per_basin_q50_nse"),
        ("q50_kge", "Per-Basin q50 KGE", "q50 KGE", "cdf_per_basin_q50_kge"),
        ("q50_mae", "Per-Basin q50 MAE", "q50 MAE [QObs(mm/d)]", "cdf_per_basin_q50_mae"),
        ("mean_pinball", "Per-Basin Mean Pinball", "Mean pinball [QObs(mm/d)]", "cdf_per_basin_mean_pinball"),
        ("q05_q95_coverage_error", "Per-Basin q05-q95 Coverage Error", "|coverage - 0.90|", "cdf_per_basin_q05_q95_coverage_error"),
        ("q10_q90_coverage_error", "Per-Basin q10-q90 Coverage Error", "|coverage - 0.80|", "cdf_per_basin_q10_q90_coverage_error"),
        ("normalized_q05_q95_width", "Per-Basin Normalized q05-q95 Width", "Mean width / mean observed Q", "cdf_per_basin_normalized_q05_q95_width"),
    ]
    for metric, title, xlabel, figure_name in cdf_specs:
        figure = save_cdf_figure(per_basin_rows, metric, title, xlabel, fig_dir, figure_name)
        if figure:
            figure["description"] = title
            figures.append(figure)

    event_specs = [
        ("event_mean_pinball", "Basin-p99 Event Mean Pinball", "Event mean pinball [QObs(mm/d)]", "cdf_basin_p99_event_mean_pinball"),
        ("peak_q50_abs_error", "Basin-p99 Peak q50 Absolute Error", "Peak q50 absolute error [QObs(mm/d)]", "cdf_basin_p99_peak_q50_abs_error"),
    ]
    for metric, title, xlabel, figure_name in event_specs:
        figure = save_cdf_figure(event_rows, metric, title, xlabel, fig_dir, figure_name)
        if figure:
            figure["description"] = title
            figures.append(figure)

    paired_specs = [
        ("mean_pinball", "Paired Per-Basin Mean Pinball Differences", "Left model - right model [QObs(mm/d)]", "cdf_paired_difference_mean_pinball"),
        ("event_mean_pinball", "Paired Basin-p99 Event Mean Pinball Differences", "Left model - right model [QObs(mm/d)]", "cdf_paired_difference_basin_p99_event_mean_pinball"),
        ("event_pinball_q095", "Paired Basin-p99 q95 Event Pinball Differences", "Left model - right model [QObs(mm/d)]", "cdf_paired_difference_basin_p99_q95_pinball"),
    ]
    for metric, title, xlabel, figure_name in paired_specs:
        figure = save_paired_cdf_figure(paired_rows, metric, title, xlabel, fig_dir, figure_name)
        if figure:
            figure["description"] = title
            figures.append(figure)

    append_figure_index(output_dir / "figure_index.csv", figures, "plot_cdf_diagnostics.py")
    return figures


def _print_summary(per_basin_rows: list[dict[str, Any]],
                   event_rows: list[dict[str, Any]],
                   paired_rows: list[dict[str, Any]],
                   figures: list[dict[str, str]],
                   output_dir: Path,
                   fig_dir: Path) -> None:
    basin_seed_pairs = {(int(row["seed"]), str(row["basin_id"])) for row in per_basin_rows}
    nse_skipped = sum(1 for row in per_basin_rows if row["q50_nse_skipped"])
    kge_skipped = sum(1 for row in per_basin_rows if row["q50_kge_skipped"])
    print(f"basin-seed pairs: {len(basin_seed_pairs)}")
    print(f"per-model basin-seed metric rows: {len(per_basin_rows)}")
    print(f"NSE skipped rows: {nse_skipped}")
    print(f"KGE skipped rows: {kge_skipped}")

    for metric, label in [
        ("q50_nse", "median q50 NSE"),
        ("q50_kge", "median q50 KGE"),
        ("mean_pinball", "median per-basin mean pinball"),
    ]:
        print(label + ":")
        medians = _median_by_model(per_basin_rows, metric)
        for model in MODEL_ORDER:
            print(f"  {model}: {_fmt(medians.get(model, math.nan))}")

    event_medians = _median_by_model(event_rows, "event_mean_pinball")
    print("median basin-p99 event mean pinball:")
    for model in MODEL_ORDER:
        print(f"  {model}: {_fmt(event_medians.get(model, math.nan))}")

    per_basin_best = min(_median_by_model(per_basin_rows, "mean_pinball").items(), key=lambda item: item[1])
    event_best = min(event_medians.items(), key=lambda item: item[1])
    print(f"best model by median per-basin mean pinball: {per_basin_best[0]} = {_fmt(per_basin_best[1])}")
    print(f"best model by median basin-p99 event mean pinball: {event_best[0]} = {_fmt(event_best[1])}")

    frozen_vs_classical = _left_better_fraction(paired_rows, "event", "event_mean_pinball",
                                                "quantumlstm_frozen", "classicallstm")
    randompair_vs_classical = _left_better_fraction(paired_rows, "basin_seed", "mean_pinball",
                                                    "randompairfeaturelstm", "classicallstm")
    print("paired CDF majority checks:")
    print(f"  quantumlstm_frozen beats classicallstm for basin-p99 events: {_fmt(frozen_vs_classical)}")
    print(f"  randompairfeaturelstm beats classicallstm for per-basin aggregate cases: {_fmt(randompair_vs_classical)}")
    print(f"CSV outputs:")
    print(f"  {output_dir / 'per_basin_metrics.csv'}")
    print(f"  {output_dir / 'per_event_metrics.csv'}")
    print(f"  {output_dir / 'paired_difference_metrics.csv'}")
    print(f"  {output_dir / 'figure_index.csv'}")
    print("generated figures:")
    for figure in figures:
        print(f"  {figure['png_path']}")
        print(f"  {figure['pdf_path']}")


def _fmt(value: float) -> str:
    return "nan" if not math.isfinite(float(value)) else f"{float(value):.6f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fig-dir", type=Path, required=True)
    parser.add_argument("--period", choices=["train", "validation", "test"], default="validation")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    run_data = collect_runs_from_csv(args.runs_csv, period=args.period, batch_size=args.batch_size)
    per_basin_rows = []
    for run in run_data:
        per_basin_rows.extend(_per_basin_rows(run))

    models = {run["model"] for run in run_data}
    event_rows = _event_rows_from_runs(run_data)
    paired_rows = []
    paired_rows.extend(_paired_per_basin_rows(per_basin_rows))
    paired_rows.extend(_paired_event_rows(event_rows))
    paired_rows.extend(_paired_event_quantile_rows(Path("experiments/results/extreme_tail_event_quantile_paired_differences.csv"), models))

    _write_outputs(args.output_dir, per_basin_rows, event_rows, paired_rows)
    figures = _make_figures(per_basin_rows, event_rows, paired_rows, args.output_dir, args.fig_dir)
    _print_summary(per_basin_rows, event_rows, paired_rows, figures, args.output_dir, args.fig_dir)


if __name__ == "__main__":
    main()
