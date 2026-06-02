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


COMPARISONS = [
    ("quantumlstm", "classicallstm"),
    ("quantumlstm", "quantumlstm_frozen"),
    ("quantumlstm", "randomfeaturelstm"),
    ("quantumlstm", "randompairfeaturelstm"),
    ("quantumlstm_frozen", "randomfeaturelstm"),
    ("quantumlstm_frozen", "randompairfeaturelstm"),
    ("randompairfeaturelstm", "classicallstm"),
    ("splitupperquantumfrozenlstm", "splitupperclassicallstm"),
    ("splitupperquantumfrozenlstm", "splitupperrandompairfeaturelstm"),
    ("splitupperrandompairfeaturelstm", "splitupperclassicallstm"),
]
BOOTSTRAP_COMPARISONS = [
    ("quantumlstm", "classicallstm"),
    ("quantumlstm", "randomfeaturelstm"),
    ("quantumlstm", "randompairfeaturelstm"),
    ("quantumlstm", "quantumlstm_frozen"),
    ("quantumlstm_frozen", "randompairfeaturelstm"),
    ("splitupperquantumfrozenlstm", "splitupperclassicallstm"),
    ("splitupperquantumfrozenlstm", "splitupperrandompairfeaturelstm"),
    ("splitupperrandompairfeaturelstm", "splitupperclassicallstm"),
]
THRESHOLD_QUANTILES = {
    "basin_p95": 95.0,
    "basin_p99": 99.0,
}
EVENT_PAIR_METRICS = [
    "peak_q50_abs_error",
    "event_mean_pinball",
    "peak_mean_pinball",
    "q05_q95_coverage_over_event",
    "q05_q95_width_at_peak",
]
BOOTSTRAP_METRICS = ["event_mean_pinball", "peak_q50_abs_error"]
RNG_SEED = 20260601


def _safe_sum(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return math.nan
    return float(np.sum(finite))


def _event_thresholds(event_threshold: str) -> dict[str, float]:
    if event_threshold == "both":
        return THRESHOLD_QUANTILES
    if event_threshold not in THRESHOLD_QUANTILES:
        raise ValueError(f"Unsupported event threshold {event_threshold}.")
    return {event_threshold: THRESHOLD_QUANTILES[event_threshold]}


def _build_events_for_seed(run: dict[str, Any],
                           threshold_types: dict[str, float],
                           min_event_gap: int,
                           min_event_length: int) -> list[dict[str, Any]]:
    events = []
    observed = run["observed"]
    basin_ids = run["basin_id"]

    for basin in sorted(set(str(value) for value in basin_ids)):
        basin_mask = np.asarray([str(value) == basin for value in basin_ids], dtype=bool)
        basin_positions = np.where(basin_mask & np.isfinite(observed))[0]
        if basin_positions.size == 0:
            continue

        basin_observed = observed[basin_positions]
        for threshold_type, percentile in threshold_types.items():
            threshold = float(np.percentile(basin_observed, percentile))
            above_positions = basin_positions[basin_observed >= threshold]
            if above_positions.size == 0:
                continue

            basin_order = {int(position): order for order, position in enumerate(basin_positions.tolist())}
            current_event = [int(above_positions[0])]
            event_counter = 0
            previous_position = int(above_positions[0])
            for position in above_positions[1:]:
                position = int(position)
                previous_order = basin_order[previous_position]
                current_order = basin_order[position]
                if current_order - previous_order <= min_event_gap:
                    current_event.append(position)
                else:
                    if len(current_event) >= min_event_length:
                        event_counter += 1
                        events.append(_make_event(seed=run["seed"],
                                                  threshold_type=threshold_type,
                                                  basin=basin,
                                                  event_counter=event_counter,
                                                  threshold=threshold,
                                                  event_positions=current_event,
                                                  basin_order=basin_order,
                                                  observed=observed))
                    current_event = [position]
                previous_position = position

            if len(current_event) >= min_event_length:
                event_counter += 1
                events.append(_make_event(seed=run["seed"],
                                          threshold_type=threshold_type,
                                          basin=basin,
                                          event_counter=event_counter,
                                          threshold=threshold,
                                          event_positions=current_event,
                                          basin_order=basin_order,
                                          observed=observed))
    return events


def _make_event(seed: int,
                threshold_type: str,
                basin: str,
                event_counter: int,
                threshold: float,
                event_positions: list[int],
                basin_order: dict[int, int],
                observed: np.ndarray) -> dict[str, Any]:
    positions = np.asarray(event_positions, dtype=np.int64)
    peak_position = int(positions[np.argmax(observed[positions])])
    start_position = int(positions[0])
    end_position = int(positions[-1])
    return {
        "event_id": f"{seed}_{threshold_type}_{basin}_{event_counter:03d}",
        "seed": seed,
        "threshold_type": threshold_type,
        "basin_id": basin,
        "threshold_value": threshold,
        "positions": positions,
        "event_start_index": basin_order[start_position],
        "event_end_index": basin_order[end_position],
        "event_start_date": "",
        "event_end_date": "",
        "duration": int(positions.size),
        "observed_peak": float(observed[peak_position]),
        "observed_peak_index": basin_order[peak_position],
        "observed_peak_date": "",
        "peak_position": peak_position,
    }


def _event_metrics_for_run(run: dict[str, Any], events_by_seed: dict[int, list[dict[str, Any]]]) -> list[dict[str, Any]]:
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
        y_hat_peak = run["y_hat"][peak_position]
        observed_event = run["observed"][positions]
        y_hat_event = run["y_hat"][positions]

        rows.append({
            "event_id": event["event_id"],
            "basin_id": event["basin_id"],
            "seed": event["seed"],
            "model": run["model"],
            "threshold_type": event["threshold_type"],
            "threshold_value": event["threshold_value"],
            "event_start_index": event["event_start_index"],
            "event_start_date": event["event_start_date"],
            "event_end_index": event["event_end_index"],
            "event_end_date": event["event_end_date"],
            "duration": event["duration"],
            "observed_peak": event["observed_peak"],
            "observed_peak_index": event["observed_peak_index"],
            "observed_peak_date": event["observed_peak_date"],
            "q005_at_peak": float(y_hat_peak[q05_idx]),
            "q01_at_peak": float(y_hat_peak[q10_idx]),
            "q05_at_peak": float(y_hat_peak[q50_idx]),
            "q09_at_peak": float(y_hat_peak[q90_idx]),
            "q095_at_peak": float(y_hat_peak[q95_idx]),
            "q50_at_peak": float(y_hat_peak[q50_idx]),
            "peak_q50_abs_error": float(run["q50_abs_error"][peak_position]),
            "event_mean_pinball": _safe_mean(run["mean_pinball_sample"][positions]),
            "peak_mean_pinball": float(run["mean_pinball_sample"][peak_position]),
            "q05_q95_coverage_over_event": _safe_mean(run["q05_q95_covered_sample"][positions]),
            "q10_q90_coverage_over_event": _safe_mean(run["q10_q90_covered_sample"][positions]),
            "q05_q95_width_at_peak": float(run["q05_q95_width_sample"][peak_position]),
            "q10_q90_width_at_peak": float(run["q10_q90_width_sample"][peak_position]),
            "peak_contained_q05_q95": float(y_hat_peak[q05_idx] <= run["observed"][peak_position] <= y_hat_peak[q95_idx]),
            "peak_contained_q10_q90": float(y_hat_peak[q10_idx] <= run["observed"][peak_position] <= y_hat_peak[q90_idx]),
            "event_sample_count": int(positions.size),
            "event_position_indices": ";".join(str(int(position)) for position in positions),
            "date_recovery": "index_based",
        })
    return rows


def _event_index(event_rows: list[dict[str, Any]]) -> dict[tuple[int, str, str, str], dict[str, Any]]:
    return {
        (int(row["seed"]), row["model"], row["threshold_type"], row["event_id"]): row
        for row in event_rows
    }


def _paired_event_rows(event_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    index = _event_index(event_rows)
    event_keys = sorted({(int(row["seed"]), row["threshold_type"], row["event_id"]) for row in event_rows})
    rows = []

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
            for metric in EVENT_PAIR_METRICS:
                diff_row[f"{metric}_diff"] = float(left[metric]) - float(right[metric])
            rows.append(diff_row)
    rows.extend(_paired_basin_rows(rows))
    return rows


def _paired_basin_rows(event_pair_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in event_pair_rows:
        grouped[(int(row["seed"]), row["threshold_type"], row["basin_id"], row["left_model"], row["right_model"])].append(row)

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
        for metric in EVENT_PAIR_METRICS:
            values = np.asarray([float(row[f"{metric}_diff"]) for row in group_rows], dtype=np.float64)
            diff_row[f"{metric}_diff"] = _safe_mean(values)
        rows.append(diff_row)
    return rows


def _bootstrap_rows(paired_rows: list[dict[str, Any]], bootstrap_samples: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(RNG_SEED)
    rows = []
    for threshold_type in THRESHOLD_QUANTILES:
        for unit_level in ["event", "basin"]:
            for left_model, right_model in BOOTSTRAP_COMPARISONS:
                source_rows = [
                    row for row in paired_rows
                    if row["level"] == unit_level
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
                        "unit_level": unit_level,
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


def _top_contributors(paired_rows: list[dict[str, Any]], top_n: int = 20) -> list[dict[str, Any]]:
    rows = []
    for threshold_type in THRESHOLD_QUANTILES:
        for left_model, right_model in COMPARISONS:
            candidates = [
                row for row in paired_rows
                if row["level"] == "event"
                and row["threshold_type"] == threshold_type
                and row["left_model"] == left_model
                and row["right_model"] == right_model
            ]
            for direction, sorted_rows in [
                ("improvement", sorted(candidates, key=lambda row: float(row["event_mean_pinball_diff"]))),
                ("worse", sorted(candidates, key=lambda row: float(row["event_mean_pinball_diff"]), reverse=True)),
            ]:
                for rank, row in enumerate(sorted_rows[:top_n], start=1):
                    rows.append({
                        "threshold_type": threshold_type,
                        "left_model": left_model,
                        "right_model": right_model,
                        "direction": direction,
                        "rank": rank,
                        "seed": row["seed"],
                        "event_id": row["event_id"],
                        "basin_id": row["basin_id"],
                        "event_mean_pinball_diff": row["event_mean_pinball_diff"],
                        "peak_q50_abs_error_diff": row["peak_q50_abs_error_diff"],
                    })
    return rows


def _model_event_summary(event_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in event_rows:
        grouped[(row["threshold_type"], row["model"])].append(row)

    for (threshold_type, model), group_rows in grouped.items():
        basins = {row["basin_id"] for row in group_rows}
        basin_seed_pairs = {(row["seed"], row["basin_id"]) for row in group_rows}
        rows.append({
            "threshold_type": threshold_type,
            "model": model,
            "event_count": len(group_rows),
            "basin_count": len(basins),
            "basin_seed_pair_count": len(basin_seed_pairs),
            "event_mean_pinball": _safe_mean(np.asarray([float(row["event_mean_pinball"]) for row in group_rows])),
            "peak_q50_abs_error": _safe_mean(np.asarray([float(row["peak_q50_abs_error"]) for row in group_rows])),
            "peak_mean_pinball": _safe_mean(np.asarray([float(row["peak_mean_pinball"]) for row in group_rows])),
            "q05_q95_coverage_over_event": _safe_mean(np.asarray([float(row["q05_q95_coverage_over_event"]) for row in group_rows])),
            "q10_q90_coverage_over_event": _safe_mean(np.asarray([float(row["q10_q90_coverage_over_event"]) for row in group_rows])),
            "q05_q95_width_at_peak": _safe_mean(np.asarray([float(row["q05_q95_width_at_peak"]) for row in group_rows])),
            "q10_q90_width_at_peak": _safe_mean(np.asarray([float(row["q10_q90_width_at_peak"]) for row in group_rows])),
        })
    return rows


def _win_fraction(paired_rows: list[dict[str, Any]],
                  level: str,
                  threshold_type: str,
                  left_model: str,
                  right_model: str,
                  metric: str) -> tuple[int, int, float]:
    rows = [
        row for row in paired_rows
        if row["level"] == level
        and row["threshold_type"] == threshold_type
        and row["left_model"] == left_model
        and row["right_model"] == right_model
    ]
    wins = sum(float(row[f"{metric}_diff"]) < 0.0 for row in rows)
    total = len(rows)
    return wins, total, wins / total if total else math.nan


def _concentration(paired_rows: list[dict[str, Any]],
                   threshold_type: str,
                   left_model: str,
                   right_model: str) -> dict[str, Any]:
    event_rows = [
        row for row in paired_rows
        if row["level"] == "event"
        and row["threshold_type"] == threshold_type
        and row["left_model"] == left_model
        and row["right_model"] == right_model
    ]
    total_diff = _safe_sum(np.asarray([float(row["event_mean_pinball_diff"]) for row in event_rows], dtype=np.float64))
    if not math.isfinite(total_diff) or total_diff >= 0.0:
        events_needed = math.nan
    else:
        cumulative = 0.0
        events_needed = 0
        for value in sorted([-float(row["event_mean_pinball_diff"]) for row in event_rows
                             if float(row["event_mean_pinball_diff"]) < 0.0], reverse=True):
            cumulative += value
            events_needed += 1
            if cumulative >= -total_diff:
                break

    basin_sums: dict[str, float] = defaultdict(float)
    for row in event_rows:
        basin_sums[row["basin_id"]] += float(row["event_mean_pinball_diff"])
    if not math.isfinite(total_diff) or total_diff >= 0.0:
        basins_needed = math.nan
    else:
        cumulative = 0.0
        basins_needed = 0
        for value in sorted([-value for value in basin_sums.values() if value < 0.0], reverse=True):
            cumulative += value
            basins_needed += 1
            if cumulative >= -total_diff:
                break

    return {
        "threshold_type": threshold_type,
        "left_model": left_model,
        "right_model": right_model,
        "total_event_mean_pinball_diff_sum": total_diff,
        "events_needed_for_net_improvement": events_needed,
        "basins_needed_for_net_improvement": basins_needed,
        "concentrated_fewer_than_10_events": math.isfinite(events_needed) and events_needed < 10,
        "concentrated_fewer_than_10_basins": math.isfinite(basins_needed) and basins_needed < 10,
    }


def _print_summary(event_rows: list[dict[str, Any]],
                   paired_rows: list[dict[str, Any]],
                   bootstrap_rows: list[dict[str, Any]],
                   concentration_rows: list[dict[str, Any]]) -> None:
    summary_rows = _model_event_summary(event_rows)

    p99_rows = [row for row in summary_rows if row["threshold_type"] == "basin_p99"]
    event_count = max(int(row["event_count"]) for row in p99_rows)
    basin_count = max(int(row["basin_count"]) for row in p99_rows)
    basin_seed_pairs = max(int(row["basin_seed_pair_count"]) for row in p99_rows)
    best_pinball = min(p99_rows, key=lambda row: float(row["event_mean_pinball"]))
    best_peak = min(p99_rows, key=lambda row: float(row["peak_q50_abs_error"]))

    print("basin_p99 event count:", event_count)
    print("basin_p99 basin count:", basin_count)
    print("basin_p99 basin-seed pair count:", basin_seed_pairs)
    print(f"best model by event mean_pinball: {best_pinball['model']} = {_format_float(float(best_pinball['event_mean_pinball']))}")
    print(f"best model by peak q50 absolute error: {best_peak['model']} = {_format_float(float(best_peak['peak_q50_abs_error']))}")
    print()

    present_models = {row["model"] for row in p99_rows}
    if "quantumlstm" in present_models:
        for right_model in ["classicallstm", "randomfeaturelstm", "randompairfeaturelstm", "quantumlstm_frozen"]:
            wins, total, pct = _win_fraction(paired_rows, "event", "basin_p99", "quantumlstm", right_model,
                                             "event_mean_pinball")
            if total:
                print(f"quantumlstm event-win fraction vs {right_model}: {wins}/{total} ({_format_float(pct)})")
        for right_model in ["classicallstm", "randomfeaturelstm", "randompairfeaturelstm"]:
            wins, total, pct = _win_fraction(paired_rows, "basin", "basin_p99", "quantumlstm", right_model,
                                             "event_mean_pinball")
            if total:
                print(f"quantumlstm basin-win fraction vs {right_model}: {wins}/{total} ({_format_float(pct)})")
    if "splitupperquantumfrozenlstm" in present_models:
        for right_model in ["splitupperclassicallstm", "splitupperrandompairfeaturelstm"]:
            wins, total, pct = _win_fraction(paired_rows, "event", "basin_p99", "splitupperquantumfrozenlstm",
                                             right_model, "event_mean_pinball")
            if total:
                print(f"splitupperquantumfrozenlstm event-win fraction vs {right_model}: "
                      f"{wins}/{total} ({_format_float(pct)})")
        for right_model in ["splitupperclassicallstm", "splitupperrandompairfeaturelstm"]:
            wins, total, pct = _win_fraction(paired_rows, "basin", "basin_p99", "splitupperquantumfrozenlstm",
                                             right_model, "event_mean_pinball")
            if total:
                print(f"splitupperquantumfrozenlstm basin-win fraction vs {right_model}: "
                      f"{wins}/{total} ({_format_float(pct)})")

    print()
    print("bootstrap all-event/all-basin 95% CI; negative means left model is better:")
    for row in bootstrap_rows:
        if row["threshold_type"] == "basin_p99" and row["metric"] in BOOTSTRAP_METRICS:
            print(f"  {row['unit_level']} {row['left_model']} - {row['right_model']} {row['metric']}: "
                  f"{_format_float(float(row['observed_mean_diff']))} "
                  f"[{_format_float(float(row['ci_low']))}, {_format_float(float(row['ci_high']))}]")

    print()
    for row in concentration_rows:
        if row["threshold_type"] == "basin_p99" and row["left_model"] == "quantumlstm":
            print(f"concentration {row['left_model']} - {row['right_model']}: "
                  f"events_needed={row['events_needed_for_net_improvement']}, "
                  f"basins_needed={row['basins_needed_for_net_improvement']}, "
                  f"<10_events={row['concentrated_fewer_than_10_events']}, "
                  f"<10_basins={row['concentrated_fewer_than_10_basins']}")

    def _find_boot(left_model: str, right_model: str, metric: str):
        return next((row for row in bootstrap_rows
                     if row["threshold_type"] == "basin_p99"
                     and row["unit_level"] == "event"
                     and row["left_model"] == left_model
                     and row["right_model"] == right_model
                     and row["metric"] == metric), None)

    if "quantumlstm" in present_models:
        q_vs_classical = _find_boot("quantumlstm", "classicallstm", "event_mean_pinball")
        q_vs_random = _find_boot("quantumlstm", "randomfeaturelstm", "event_mean_pinball")
        q_vs_pairwise = _find_boot("quantumlstm", "randompairfeaturelstm", "event_mean_pinball")
        q_vs_frozen = _find_boot("quantumlstm", "quantumlstm_frozen", "event_mean_pinball")
        if q_vs_classical is not None and q_vs_random is not None and q_vs_frozen is not None:
            survives = float(q_vs_classical["ci_high"]) < 0.0 and float(q_vs_random["ci_high"]) < 0.0
            if q_vs_pairwise is not None:
                survives = survives and float(q_vs_pairwise["ci_high"]) < 0.0
            frozen_better = float(q_vs_frozen["observed_mean_diff"]) > 0.0
            print()
            print(f"does quantumlstm p99 signal survive event-level audit: {survives}")
            print(f"is quantumlstm_frozen better than trainable quantum at event level: {frozen_better}")
    if "splitupperquantumfrozenlstm" in present_models:
        split_vs_classical = _find_boot("splitupperquantumfrozenlstm", "splitupperclassicallstm",
                                        "event_mean_pinball")
        split_vs_random = _find_boot("splitupperquantumfrozenlstm", "splitupperrandompairfeaturelstm",
                                     "event_mean_pinball")
        if split_vs_classical is not None and split_vs_random is not None:
            survives = float(split_vs_classical["ci_high"]) < 0.0 and float(split_vs_random["ci_high"]) < 0.0
            print()
            print(f"does splitupperquantumfrozenlstm p99 signal survive event-level audit: {survives}")


def _event_columns() -> list[str]:
    return [
        "event_id",
        "basin_id",
        "seed",
        "model",
        "threshold_type",
        "threshold_value",
        "event_start_index",
        "event_start_date",
        "event_end_index",
        "event_end_date",
        "duration",
        "observed_peak",
        "observed_peak_index",
        "observed_peak_date",
        "q005_at_peak",
        "q01_at_peak",
        "q05_at_peak",
        "q09_at_peak",
        "q095_at_peak",
        "q50_at_peak",
        "peak_q50_abs_error",
        "event_mean_pinball",
        "peak_mean_pinball",
        "q05_q95_coverage_over_event",
        "q10_q90_coverage_over_event",
        "q05_q95_width_at_peak",
        "q10_q90_width_at_peak",
        "peak_contained_q05_q95",
        "peak_contained_q10_q90",
        "event_sample_count",
        "event_position_indices",
        "date_recovery",
    ]


def _paired_columns() -> list[str]:
    return [
        "level",
        "seed",
        "threshold_type",
        "event_id",
        "basin_id",
        "left_model",
        "right_model",
        *[f"{metric}_diff" for metric in EVENT_PAIR_METRICS],
    ]


def _bootstrap_columns() -> list[str]:
    return [
        "threshold_type",
        "unit_level",
        "left_model",
        "right_model",
        "metric",
        "n_units",
        "observed_mean_diff",
        "ci_low",
        "ci_high",
        "bootstrap_samples",
    ]


def _top_columns() -> list[str]:
    return [
        "threshold_type",
        "left_model",
        "right_model",
        "direction",
        "rank",
        "seed",
        "event_id",
        "basin_id",
        "event_mean_pinball_diff",
        "peak_q50_abs_error_diff",
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-csv", type=Path,
                        default=Path("experiments/results/full_camels_random_feature_ablation_metrics.csv"))
    parser.add_argument("--period", choices=["train", "validation", "test"], default="validation")
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/results"))
    parser.add_argument("--event-threshold", choices=["basin_p95", "basin_p99", "both"], default="basin_p99")
    parser.add_argument("--min-event-gap", type=int, default=1)
    parser.add_argument("--min-event-length", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    args = parser.parse_args()

    threshold_types = _event_thresholds(args.event_threshold)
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

    event_rows = []
    for run in run_data:
        event_rows.extend(_event_metrics_for_run(run, events_by_seed))

    paired_rows = _paired_event_rows(event_rows)
    bootstrap_rows = _bootstrap_rows(paired_rows, args.bootstrap_samples)
    top_rows = _top_contributors(paired_rows)
    concentration_rows = [
        _concentration(paired_rows, threshold_type, left_model, right_model)
        for threshold_type in threshold_types
        for left_model, right_model in BOOTSTRAP_COMPARISONS
    ]

    event_path = args.output_dir / "extreme_tail_event_metrics.csv"
    paired_path = args.output_dir / "extreme_tail_event_paired_differences.csv"
    bootstrap_path = args.output_dir / "extreme_tail_event_bootstrap_summary.csv"
    top_path = args.output_dir / "extreme_tail_event_top_contributors.csv"

    _write_csv(event_path, event_rows, _event_columns())
    _write_csv(paired_path, paired_rows, _paired_columns())
    _write_csv(bootstrap_path, bootstrap_rows, _bootstrap_columns())
    _write_csv(top_path, top_rows, _top_columns())

    print()
    print(f"event metrics csv: {event_path}")
    print(f"paired differences csv: {paired_path}")
    print(f"bootstrap summary csv: {bootstrap_path}")
    print(f"top contributors csv: {top_path}")
    print()
    _print_summary(event_rows, paired_rows, bootstrap_rows, concentration_rows)
    print()
    print("Assumptions:")
    print("  basin ids are read from dataset.lookup_table in dataloader order.")
    print("  exact dates were not available from lookup_table; event adjacency is within-basin validation sample order.")
    print("  events are defined from observed physical QObs(mm/d) only.")
    print("  default min-event-gap=1 means consecutive above-threshold validation samples are one event.")
    print("  metrics are physical QObs(mm/d) after the saved train_data scaler inverse transform.")
    print("  no RegressionTester export path is used.")


if __name__ == "__main__":
    main()
