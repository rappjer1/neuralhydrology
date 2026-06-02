import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from audit_extreme_tail import (
    _collect_run,
    _format_float,
    _get_quantile_index,
    _read_run_dirs_from_csv,
    _safe_mean,
    _write_csv,
)
from audit_extreme_tail_events import _build_events_for_seed


THRESHOLD_QUANTILES = {
    "basin_p95": 95.0,
    "basin_p99": 99.0,
}
COMPARISONS = [
    ("quantumlstm_frozen", "classicallstm"),
    ("quantumlstm_frozen", "randompairfeaturelstm"),
    ("quantumlstm", "classicallstm"),
    ("quantumlstm", "randompairfeaturelstm"),
    ("quantumlstm", "quantumlstm_frozen"),
    ("splitupperquantumfrozenlstm", "splitupperclassicallstm"),
    ("splitupperquantumfrozenlstm", "splitupperrandompairfeaturelstm"),
    ("splitupperrandompairfeaturelstm", "splitupperclassicallstm"),
]
BOOTSTRAP_METRICS = [
    "event_pinball_q050",
    "event_pinball_q090",
    "event_pinball_q095",
    "q50_abs_error_at_peak",
    "upper_miss_q095",
    "q05_q95_width_at_peak",
]
RNG_SEED = 20260601


def _q_label(quantile: float) -> str:
    return f"q{int(round(quantile * 100)):03d}"


def _thresholds(include_basin_p95: bool) -> dict[str, float]:
    if include_basin_p95:
        return THRESHOLD_QUANTILES
    return {"basin_p99": THRESHOLD_QUANTILES["basin_p99"]}


def _safe_median(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return math.nan
    return float(np.median(finite))


def _event_rows_for_run(run: dict[str, Any], events_by_seed: dict[int, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    quantiles = run["quantiles"]
    q05_idx = _get_quantile_index(quantiles, 0.05)
    q10_idx = _get_quantile_index(quantiles, 0.1)
    q50_idx = _get_quantile_index(quantiles, 0.5)
    q90_idx = _get_quantile_index(quantiles, 0.9)
    q95_idx = _get_quantile_index(quantiles, 0.95)

    rows = []
    for event in events_by_seed[run["seed"]]:
        positions = event["positions"]
        peak_position = event["peak_position"]
        observed_peak = float(run["observed"][peak_position])
        y_hat_peak = run["y_hat"][peak_position]
        pinball_event = run["pinball_by_quantile"][positions]
        pinball_peak = run["pinball_by_quantile"][peak_position]

        row = {
            "event_id": event["event_id"],
            "basin_id": event["basin_id"],
            "seed": event["seed"],
            "model": run["model"],
            "threshold_type": event["threshold_type"],
            "event_start_index": event["event_start_index"],
            "event_end_index": event["event_end_index"],
            "duration": event["duration"],
            "observed_peak": observed_peak,
            "observed_peak_index": event["observed_peak_index"],
            "q50_abs_error_at_peak": float(abs(y_hat_peak[q50_idx] - observed_peak)),
            "q50_signed_error_at_peak": float(y_hat_peak[q50_idx] - observed_peak),
            "q90_signed_error_at_peak": float(y_hat_peak[q90_idx] - observed_peak),
            "q95_signed_error_at_peak": float(y_hat_peak[q95_idx] - observed_peak),
            "upper_miss_q090": float(observed_peak > y_hat_peak[q90_idx]),
            "upper_miss_q095": float(observed_peak > y_hat_peak[q95_idx]),
            "lower_miss_q005": float(observed_peak < y_hat_peak[q05_idx]),
            "lower_miss_q010": float(observed_peak < y_hat_peak[q10_idx]),
            "q05_q95_coverage": _safe_mean(run["q05_q95_covered_sample"][positions]),
            "q10_q90_coverage": _safe_mean(run["q10_q90_covered_sample"][positions]),
            "q05_q95_width_at_peak": float(run["q05_q95_width_sample"][peak_position]),
            "q10_q90_width_at_peak": float(run["q10_q90_width_sample"][peak_position]),
            "date_recovery": "index_based",
        }
        for idx, quantile in enumerate(quantiles):
            label = _q_label(quantile)
            row[f"event_pinball_{label}"] = _safe_mean(pinball_event[:, idx])
            row[f"peak_pinball_{label}"] = float(pinball_peak[idx])
            row[f"qhat_{label}_at_peak"] = float(y_hat_peak[idx])
        rows.append(row)
    return rows


def _summary_rows(event_rows: list[dict[str, Any]], quantiles: list[float]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in event_rows:
        grouped[(row["threshold_type"], row["model"])].append(row)

    rows = []
    for (threshold_type, model), group_rows in sorted(grouped.items()):
        summary = {
            "threshold_type": threshold_type,
            "model": model,
            "event_count": len(group_rows),
            "basin_count": len({row["basin_id"] for row in group_rows}),
            "basin_seed_pair_count": len({(row["seed"], row["basin_id"]) for row in group_rows}),
            "duration_mean": _safe_mean(np.asarray([float(row["duration"]) for row in group_rows])),
            "observed_peak_mean": _safe_mean(np.asarray([float(row["observed_peak"]) for row in group_rows])),
            "q50_abs_error_at_peak_mean": _safe_mean(np.asarray([float(row["q50_abs_error_at_peak"]) for row in group_rows])),
            "q50_signed_error_at_peak_mean": _safe_mean(np.asarray([float(row["q50_signed_error_at_peak"]) for row in group_rows])),
            "q90_signed_error_at_peak_mean": _safe_mean(np.asarray([float(row["q90_signed_error_at_peak"]) for row in group_rows])),
            "q95_signed_error_at_peak_mean": _safe_mean(np.asarray([float(row["q95_signed_error_at_peak"]) for row in group_rows])),
            "q50_signed_error_at_peak_median": _safe_median(np.asarray([float(row["q50_signed_error_at_peak"]) for row in group_rows])),
            "q90_signed_error_at_peak_median": _safe_median(np.asarray([float(row["q90_signed_error_at_peak"]) for row in group_rows])),
            "q95_signed_error_at_peak_median": _safe_median(np.asarray([float(row["q95_signed_error_at_peak"]) for row in group_rows])),
            "upper_miss_q090_rate": _safe_mean(np.asarray([float(row["upper_miss_q090"]) for row in group_rows])),
            "upper_miss_q095_rate": _safe_mean(np.asarray([float(row["upper_miss_q095"]) for row in group_rows])),
            "lower_miss_q005_rate": _safe_mean(np.asarray([float(row["lower_miss_q005"]) for row in group_rows])),
            "lower_miss_q010_rate": _safe_mean(np.asarray([float(row["lower_miss_q010"]) for row in group_rows])),
            "q05_q95_coverage_mean": _safe_mean(np.asarray([float(row["q05_q95_coverage"]) for row in group_rows])),
            "q10_q90_coverage_mean": _safe_mean(np.asarray([float(row["q10_q90_coverage"]) for row in group_rows])),
            "q05_q95_width_at_peak_mean": _safe_mean(np.asarray([float(row["q05_q95_width_at_peak"]) for row in group_rows])),
            "q10_q90_width_at_peak_mean": _safe_mean(np.asarray([float(row["q10_q90_width_at_peak"]) for row in group_rows])),
        }
        for quantile in quantiles:
            label = _q_label(quantile)
            summary[f"event_pinball_{label}_mean"] = _safe_mean(
                np.asarray([float(row[f"event_pinball_{label}"]) for row in group_rows]))
            summary[f"peak_pinball_{label}_mean"] = _safe_mean(
                np.asarray([float(row[f"peak_pinball_{label}"]) for row in group_rows]))
        rows.append(summary)
    return rows


def _event_index(event_rows: list[dict[str, Any]]) -> dict[tuple[int, str, str, str], dict[str, Any]]:
    return {
        (int(row["seed"]), row["model"], row["threshold_type"], row["event_id"]): row
        for row in event_rows
    }


def _paired_event_rows(event_rows: list[dict[str, Any]], quantiles: list[float]) -> list[dict[str, Any]]:
    index = _event_index(event_rows)
    event_keys = sorted({(int(row["seed"]), row["threshold_type"], row["event_id"]) for row in event_rows})
    rows = []
    base_metrics = [
        "q50_abs_error_at_peak",
        "upper_miss_q095",
        "q05_q95_width_at_peak",
        "q05_q95_coverage",
    ]

    for seed, threshold_type, event_id in event_keys:
        for left_model, right_model in COMPARISONS:
            left = index.get((seed, left_model, threshold_type, event_id))
            right = index.get((seed, right_model, threshold_type, event_id))
            if left is None or right is None:
                continue

            diff_row = {
                "level": "event",
                "seed": seed,
                "threshold_type": threshold_type,
                "event_id": event_id,
                "basin_id": left["basin_id"],
                "left_model": left_model,
                "right_model": right_model,
            }
            for metric in base_metrics:
                diff_row[f"{metric}_diff"] = float(left[metric]) - float(right[metric])
            for quantile in quantiles:
                label = _q_label(quantile)
                for prefix in ["event_pinball", "peak_pinball"]:
                    metric = f"{prefix}_{label}"
                    diff_row[f"{metric}_diff"] = float(left[metric]) - float(right[metric])
            rows.append(diff_row)

    rows.extend(_paired_basin_rows(rows, quantiles))
    return rows


def _paired_basin_rows(event_pair_rows: list[dict[str, Any]], quantiles: list[float]) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in event_pair_rows:
        grouped[(int(row["seed"]), row["threshold_type"], row["basin_id"], row["left_model"], row["right_model"])].append(row)

    metrics = [
        "q50_abs_error_at_peak",
        "upper_miss_q095",
        "q05_q95_width_at_peak",
        "q05_q95_coverage",
    ]
    for quantile in quantiles:
        label = _q_label(quantile)
        metrics.extend([f"event_pinball_{label}", f"peak_pinball_{label}"])

    rows = []
    for (seed, threshold_type, basin_id, left_model, right_model), group_rows in grouped.items():
        diff_row = {
            "level": "basin",
            "seed": seed,
            "threshold_type": threshold_type,
            "event_id": "",
            "basin_id": basin_id,
            "left_model": left_model,
            "right_model": right_model,
        }
        for metric in metrics:
            values = np.asarray([float(row[f"{metric}_diff"]) for row in group_rows], dtype=np.float64)
            diff_row[f"{metric}_diff"] = _safe_mean(values)
        rows.append(diff_row)
    return rows


def _bootstrap_rows(paired_rows: list[dict[str, Any]], bootstrap_samples: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(RNG_SEED)
    rows = []
    for threshold_type in sorted({row["threshold_type"] for row in paired_rows}):
        for level in ["event", "basin"]:
            for left_model, right_model in COMPARISONS:
                source_rows = [
                    row for row in paired_rows
                    if row["level"] == level
                    and row["threshold_type"] == threshold_type
                    and row["left_model"] == left_model
                    and row["right_model"] == right_model
                ]
                if not source_rows:
                    continue
                for metric in BOOTSTRAP_METRICS:
                    values = np.asarray([float(row[f"{metric}_diff"]) for row in source_rows], dtype=np.float64)
                    values = values[np.isfinite(values)]
                    if values.size == 0:
                        continue
                    boot_means = np.empty(bootstrap_samples, dtype=np.float64)
                    for idx in range(bootstrap_samples):
                        boot_means[idx] = float(np.mean(rng.choice(values, size=values.size, replace=True)))
                    rows.append({
                        "threshold_type": threshold_type,
                        "level": level,
                        "left_model": left_model,
                        "right_model": right_model,
                        "metric": metric,
                        "n_units": int(values.size),
                        "observed_mean_diff": float(np.mean(values)),
                        "ci_low": float(np.percentile(boot_means, 2.5)),
                        "ci_high": float(np.percentile(boot_means, 97.5)),
                        "bootstrap_samples": bootstrap_samples,
                    })
    return rows


def _best_model(summary_rows: list[dict[str, Any]], threshold_type: str, metric: str) -> dict[str, Any]:
    candidates = [row for row in summary_rows if row["threshold_type"] == threshold_type]
    return min(candidates, key=lambda row: float(row[metric]))


def _paired_mean(paired_rows: list[dict[str, Any]],
                 threshold_type: str,
                 level: str,
                 left_model: str,
                 right_model: str,
                 metric: str) -> float:
    values = np.asarray([
        float(row[f"{metric}_diff"]) for row in paired_rows
        if row["threshold_type"] == threshold_type
        and row["level"] == level
        and row["left_model"] == left_model
        and row["right_model"] == right_model
    ], dtype=np.float64)
    return _safe_mean(values)


def _print_summary(summary_rows: list[dict[str, Any]],
                   paired_rows: list[dict[str, Any]],
                   bootstrap_rows: list[dict[str, Any]],
                   quantiles: list[float]) -> None:
    threshold_type = "basin_p99"
    present_models = {row["model"] for row in summary_rows if row["threshold_type"] == threshold_type}
    print("best model by basin_p99 event pinball at each quantile:")
    for quantile in quantiles:
        metric = f"event_pinball_{_q_label(quantile)}_mean"
        best = _best_model(summary_rows, threshold_type, metric)
        print(f"  q{quantile:g}: {best['model']} = {_format_float(float(best[metric]))}")

    print()
    print("best model by basin_p99 peak-day pinball at each quantile:")
    for quantile in quantiles:
        metric = f"peak_pinball_{_q_label(quantile)}_mean"
        best = _best_model(summary_rows, threshold_type, metric)
        print(f"  q{quantile:g}: {best['model']} = {_format_float(float(best[metric]))}")

    best_q50 = _best_model(summary_rows, threshold_type, "q50_abs_error_at_peak_mean")
    print()
    print(f"best model by q50 peak absolute error: {best_q50['model']} = "
          f"{_format_float(float(best_q50['q50_abs_error_at_peak_mean']))}")
    print("q95 upper miss rate by model:")
    for row in sorted([row for row in summary_rows if row["threshold_type"] == threshold_type],
                      key=lambda row: row["model"]):
        print(f"  {row['model']}: {_format_float(float(row['upper_miss_q095_rate']))}")
    print("q05-q95 width at peak by model:")
    for row in sorted([row for row in summary_rows if row["threshold_type"] == threshold_type],
                      key=lambda row: row["model"]):
        print(f"  {row['model']}: {_format_float(float(row['q05_q95_width_at_peak_mean']))}")

    print()
    if "quantumlstm_frozen" in present_models:
        print("frozen quantum paired event differences; negative means frozen quantum has lower loss/error:")
        for right_model in ["classicallstm", "randompairfeaturelstm"]:
            parts = []
            for quantile in quantiles:
                metric = f"event_pinball_{_q_label(quantile)}"
                parts.append(f"q{quantile:g}={_format_float(_paired_mean(paired_rows, threshold_type, 'event', 'quantumlstm_frozen', right_model, metric))}")
            width = _paired_mean(paired_rows, threshold_type, "event", "quantumlstm_frozen", right_model,
                                 "q05_q95_width_at_peak")
            miss = _paired_mean(paired_rows, threshold_type, "event", "quantumlstm_frozen", right_model,
                                "upper_miss_q095")
            print(f"  quantumlstm_frozen - {right_model}: {', '.join(parts)}, "
                  f"q95_miss_diff={_format_float(miss)}, width_diff={_format_float(width)}")
    if "splitupperquantumfrozenlstm" in present_models:
        print("split upper frozen quantum paired event differences; negative means split quantum has lower loss/error:")
        for right_model in ["splitupperclassicallstm", "splitupperrandompairfeaturelstm"]:
            parts = []
            for quantile in quantiles:
                metric = f"event_pinball_{_q_label(quantile)}"
                parts.append(f"q{quantile:g}={_format_float(_paired_mean(paired_rows, threshold_type, 'event', 'splitupperquantumfrozenlstm', right_model, metric))}")
            width = _paired_mean(paired_rows, threshold_type, "event", "splitupperquantumfrozenlstm", right_model,
                                 "q05_q95_width_at_peak")
            miss = _paired_mean(paired_rows, threshold_type, "event", "splitupperquantumfrozenlstm", right_model,
                                "upper_miss_q095")
            print(f"  splitupperquantumfrozenlstm - {right_model}: {', '.join(parts)}, "
                  f"q95_miss_diff={_format_float(miss)}, width_diff={_format_float(width)}")

    if "quantumlstm" in present_models and "quantumlstm_frozen" in present_models:
        print()
        print("trainable quantum minus frozen quantum by event pinball quantile:")
        parts = []
        for quantile in quantiles:
            metric = f"event_pinball_{_q_label(quantile)}"
            parts.append(f"q{quantile:g}={_format_float(_paired_mean(paired_rows, threshold_type, 'event', 'quantumlstm', 'quantumlstm_frozen', metric))}")
        print(f"  {', '.join(parts)}")

    print()
    print("bootstrap 95% CI for selected basin_p99 event-level differences:")
    wanted = {
        ("quantumlstm_frozen", "randompairfeaturelstm"),
        ("quantumlstm", "quantumlstm_frozen"),
        ("quantumlstm", "randompairfeaturelstm"),
    }
    for row in bootstrap_rows:
        if (row["threshold_type"] == threshold_type
                and row["level"] == "event"
                and (row["left_model"], row["right_model"]) in wanted):
            print(f"  {row['left_model']} - {row['right_model']} {row['metric']}: "
                  f"{_format_float(float(row['observed_mean_diff']))} "
                  f"[{_format_float(float(row['ci_low']))}, {_format_float(float(row['ci_high']))}]")

    if "quantumlstm_frozen" in present_models and "randompairfeaturelstm" in present_models:
        frozen_vs_pair_q90 = _paired_mean(paired_rows, threshold_type, "event", "quantumlstm_frozen",
                                          "randompairfeaturelstm", "event_pinball_q090")
        frozen_vs_pair_q95 = _paired_mean(paired_rows, threshold_type, "event", "quantumlstm_frozen",
                                          "randompairfeaturelstm", "event_pinball_q095")
        frozen_vs_pair_q50 = _paired_mean(paired_rows, threshold_type, "event", "quantumlstm_frozen",
                                          "randompairfeaturelstm", "event_pinball_q050")
        frozen_vs_pair_width = _paired_mean(paired_rows, threshold_type, "event", "quantumlstm_frozen",
                                            "randompairfeaturelstm", "q05_q95_width_at_peak")
        frozen_vs_pair_miss = _paired_mean(paired_rows, threshold_type, "event", "quantumlstm_frozen",
                                           "randompairfeaturelstm", "upper_miss_q095")
        category = "upper-tail q90/q95 improvement"
        if abs(frozen_vs_pair_q50) > max(abs(frozen_vs_pair_q90), abs(frozen_vs_pair_q95)):
            category = "median/q50 improvement"
        if frozen_vs_pair_width > 0 and frozen_vs_pair_miss < 0:
            category = f"{category} with interval widening/coverage contribution"
        print()
        print(f"frozen quantum advantage category vs randompairfeaturelstm: {category}")

    if "quantumlstm" in present_models and "quantumlstm_frozen" in present_models:
        trainable_better_metrics = []
        for quantile in quantiles:
            metric = f"event_pinball_{_q_label(quantile)}"
            if _paired_mean(paired_rows, threshold_type, "event", "quantumlstm", "quantumlstm_frozen", metric) < 0.0:
                trainable_better_metrics.append(f"q{quantile:g}")
        print(f"trainable quantum better than frozen quantum by event pinball quantile: {trainable_better_metrics or 'none'}")

    if "randompairfeaturelstm" in present_models and "quantumlstm_frozen" in present_models:
        randompair_upper_matches = []
        for quantile in [0.9, 0.95]:
            metric = f"event_pinball_{_q_label(quantile)}_mean"
            frozen = next(row for row in summary_rows
                          if row["threshold_type"] == threshold_type and row["model"] == "quantumlstm_frozen")
            pairwise = next(row for row in summary_rows
                            if row["threshold_type"] == threshold_type and row["model"] == "randompairfeaturelstm")
            if float(pairwise[metric]) <= float(frozen[metric]):
                randompair_upper_matches.append(f"q{quantile:g}")
        print(f"randompairfeaturelstm matches/beats frozen quantum for upper-tail event pinball: {randompair_upper_matches or 'none'}")


def _summary_columns(quantiles: list[float]) -> list[str]:
    columns = [
        "threshold_type",
        "model",
        "event_count",
        "basin_count",
        "basin_seed_pair_count",
        "duration_mean",
        "observed_peak_mean",
        "q50_abs_error_at_peak_mean",
        "q50_signed_error_at_peak_mean",
        "q90_signed_error_at_peak_mean",
        "q95_signed_error_at_peak_mean",
        "q50_signed_error_at_peak_median",
        "q90_signed_error_at_peak_median",
        "q95_signed_error_at_peak_median",
        "upper_miss_q090_rate",
        "upper_miss_q095_rate",
        "lower_miss_q005_rate",
        "lower_miss_q010_rate",
        "q05_q95_coverage_mean",
        "q10_q90_coverage_mean",
        "q05_q95_width_at_peak_mean",
        "q10_q90_width_at_peak_mean",
    ]
    for quantile in quantiles:
        label = _q_label(quantile)
        columns.extend([f"event_pinball_{label}_mean", f"peak_pinball_{label}_mean"])
    return columns


def _paired_columns(quantiles: list[float]) -> list[str]:
    columns = [
        "level",
        "seed",
        "threshold_type",
        "event_id",
        "basin_id",
        "left_model",
        "right_model",
        "q50_abs_error_at_peak_diff",
        "upper_miss_q095_diff",
        "q05_q95_width_at_peak_diff",
        "q05_q95_coverage_diff",
    ]
    for quantile in quantiles:
        label = _q_label(quantile)
        columns.extend([f"event_pinball_{label}_diff", f"peak_pinball_{label}_diff"])
    return columns


def _bootstrap_columns() -> list[str]:
    return [
        "threshold_type",
        "level",
        "left_model",
        "right_model",
        "metric",
        "n_units",
        "observed_mean_diff",
        "ci_low",
        "ci_high",
        "bootstrap_samples",
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-csv", type=Path,
                        default=Path("experiments/results/full_camels_pairwise_random_feature_metrics.csv"))
    parser.add_argument("--period", choices=["train", "validation", "test"], default="validation")
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/results"))
    parser.add_argument("--event-threshold", choices=["basin_p99"], default="basin_p99")
    parser.add_argument("--also-basin-p95", action="store_true")
    parser.add_argument("--min-event-gap", type=int, default=1)
    parser.add_argument("--min-event-length", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    args = parser.parse_args()

    threshold_types = {"basin_p99": THRESHOLD_QUANTILES["basin_p99"]}
    if args.also_basin_p95:
        threshold_types = {"basin_p95": THRESHOLD_QUANTILES["basin_p95"], **threshold_types}

    run_dirs = _read_run_dirs_from_csv(args.runs_csv)
    if not run_dirs:
        raise ValueError("No run directories found.")

    run_data = []
    for run_dir in run_dirs:
        print(f"evaluating {run_dir}")
        run_data.append(_collect_run(run_dir=run_dir, period=args.period, batch_size=args.batch_size))

    first_by_seed = {}
    for run in run_data:
        first_by_seed.setdefault(run["seed"], run)
    events_by_seed = {
        seed: _build_events_for_seed(run=run,
                                     threshold_types=threshold_types,
                                     min_event_gap=args.min_event_gap,
                                     min_event_length=args.min_event_length)
        for seed, run in first_by_seed.items()
    }

    quantiles = run_data[0]["quantiles"]
    event_rows = []
    for run in run_data:
        event_rows.extend(_event_rows_for_run(run, events_by_seed))

    summary_rows = _summary_rows(event_rows, quantiles)
    paired_rows = _paired_event_rows(event_rows, quantiles)
    bootstrap_rows = _bootstrap_rows(paired_rows, args.bootstrap_samples)

    summary_path = args.output_dir / "extreme_tail_event_quantile_summary.csv"
    paired_path = args.output_dir / "extreme_tail_event_quantile_paired_differences.csv"
    bootstrap_path = args.output_dir / "extreme_tail_event_quantile_bootstrap.csv"

    _write_csv(summary_path, summary_rows, _summary_columns(quantiles))
    _write_csv(paired_path, paired_rows, _paired_columns(quantiles))
    _write_csv(bootstrap_path, bootstrap_rows, _bootstrap_columns())

    print()
    print(f"summary csv: {summary_path}")
    print(f"paired differences csv: {paired_path}")
    print(f"bootstrap csv: {bootstrap_path}")
    print()
    _print_summary(summary_rows, paired_rows, bootstrap_rows, quantiles)
    print()
    print("Assumptions:")
    print("  basin ids are read from dataset.lookup_table in dataloader order.")
    print("  exact dates were not available from lookup_table; event adjacency is within-basin validation sample order.")
    print("  events are defined from observed physical QObs(mm/d) only.")
    print("  metrics are physical QObs(mm/d) after the saved train_data scaler inverse transform.")
    print("  no RegressionTester export path is used.")


if __name__ == "__main__":
    main()
