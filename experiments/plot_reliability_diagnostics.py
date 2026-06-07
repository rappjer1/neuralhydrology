import argparse
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from audit_extreme_tail_events import _build_events_for_seed
from diagnostic_plot_utils import (
    MODEL_ORDER,
    QUANTILES,
    append_figure_index,
    collect_runs_from_csv,
    finite_mask,
    get_quantile_indices,
    save_reliability_figure,
    write_csv,
)


SUBSET_TITLES = {
    "global": "Reliability: All Validation Samples",
    "common_flow_p50_p90": "Reliability: Common Flow p50-p90",
    "upper_flow_p90_p99": "Reliability: Upper Flow p90-p99",
    "basin_p99_events": "Reliability: Basin-p99 Event Peaks",
}
EVENT_QUANTILE_COLUMNS = {
    0.05: "q005_at_peak",
    0.1: "q01_at_peak",
    0.5: "q50_at_peak",
    0.9: "q09_at_peak",
    0.95: "q095_at_peak",
}


def _sample_reliability_rows(run: dict[str, Any]) -> list[dict[str, Any]]:
    quantile_indices = get_quantile_indices(run["quantiles"])
    valid = finite_mask(run)
    observed = run["observed"]
    finite_observed = observed[valid]
    if finite_observed.size == 0:
        return []

    p50 = float(np.percentile(finite_observed, 50))
    p90 = float(np.percentile(finite_observed, 90))
    p99 = float(np.percentile(finite_observed, 99))
    subset_masks = {
        "global": valid,
        "common_flow_p50_p90": valid & (observed > p50) & (observed <= p90),
        "upper_flow_p90_p99": valid & (observed > p90) & (observed <= p99),
    }

    rows = []
    for subset, mask in subset_masks.items():
        for quantile in QUANTILES:
            qidx = quantile_indices[quantile]
            qhat = run["y_hat"][:, qidx]
            qmask = mask & np.isfinite(qhat)
            count = int(np.sum(qmask))
            hits = int(np.sum(observed[qmask] <= qhat[qmask])) if count else 0
            rows.append({
                "subset": subset,
                "model": run["model"],
                "seed": run["seed"],
                "quantile": quantile,
                "observed_fraction": hits / count if count else math.nan,
                "hit_count": hits,
                "sample_count": count,
            })
    return rows


def _event_reliability_rows_from_runs(run_data: list[dict[str, Any]]) -> list[dict[str, Any]]:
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
        quantile_indices = get_quantile_indices(run["quantiles"])
        events = events_by_seed[run["seed"]]
        for quantile in EVENT_QUANTILE_COLUMNS:
            qidx = quantile_indices[quantile]
            observed_values = []
            predicted_values = []
            for event in events:
                peak_position = event["peak_position"]
                observed_values.append(float(run["observed"][peak_position]))
                predicted_values.append(float(run["y_hat"][peak_position, qidx]))
            observed = np.asarray(observed_values, dtype=np.float64)
            qhat = np.asarray(predicted_values, dtype=np.float64)
            mask = np.isfinite(observed) & np.isfinite(qhat)
            count = int(np.sum(mask))
            hits = int(np.sum(observed[mask] <= qhat[mask])) if count else 0
            rows.append({
                "subset": "basin_p99_events",
                "model": run["model"],
                "seed": int(run["seed"]),
                "quantile": quantile,
                "observed_fraction": hits / count if count else math.nan,
                "hit_count": hits,
                "sample_count": count,
            })
    return rows


def _aggregate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, float], dict[str, int]] = defaultdict(lambda: {"hit_count": 0, "sample_count": 0})
    for row in rows:
        if str(row["seed"]) == "all":
            continue
        key = (row["subset"], row["model"], float(row["quantile"]))
        grouped[key]["hit_count"] += int(row["hit_count"])
        grouped[key]["sample_count"] += int(row["sample_count"])

    aggregate = []
    for (subset, model, quantile), counts in sorted(grouped.items()):
        sample_count = counts["sample_count"]
        aggregate.append({
            "subset": subset,
            "model": model,
            "seed": "all",
            "quantile": quantile,
            "observed_fraction": counts["hit_count"] / sample_count if sample_count else math.nan,
            "hit_count": counts["hit_count"],
            "sample_count": sample_count,
        })
    return aggregate


def _make_figures(rows: list[dict[str, Any]], output_dir: Path, fig_dir: Path) -> list[dict[str, str]]:
    figure_specs = [
        ("global", "reliability_global"),
        ("common_flow_p50_p90", "reliability_common_flow_p50_p90"),
        ("upper_flow_p90_p99", "reliability_upper_flow_p90_p99"),
        ("basin_p99_events", "reliability_basin_p99_events"),
    ]
    figures = []
    for subset, figure_name in figure_specs:
        figure = save_reliability_figure(summary_rows=rows,
                                         subset=subset,
                                         title=SUBSET_TITLES[subset],
                                         fig_dir=fig_dir,
                                         figure_name=figure_name)
        if figure:
            figure["description"] = SUBSET_TITLES[subset]
            figures.append(figure)
    append_figure_index(output_dir / "figure_index.csv", figures, "plot_reliability_diagnostics.py")
    return figures


def _print_summary(rows: list[dict[str, Any]], figures: list[dict[str, str]], output_dir: Path) -> None:
    print("reliability aggregate observed fractions:")
    aggregate = [row for row in rows if str(row["seed"]) == "all"]
    for subset in ["global", "common_flow_p50_p90", "upper_flow_p90_p99", "basin_p99_events"]:
        print(f"  subset: {subset}")
        subset_rows = [row for row in aggregate if row["subset"] == subset]
        for model in MODEL_ORDER:
            model_rows = sorted([row for row in subset_rows if row["model"] == model],
                                key=lambda row: float(row["quantile"]))
            if not model_rows:
                continue
            values = ", ".join(f"q{float(row['quantile']):g}={float(row['observed_fraction']):.6f}"
                               for row in model_rows)
            count = model_rows[0]["sample_count"]
            print(f"    {model} n={count}: {values}")
    print("CSV outputs:")
    print(f"  {output_dir / 'reliability_summary.csv'}")
    print(f"  {output_dir / 'figure_index.csv'}")
    print("generated figures:")
    for figure in figures:
        print(f"  {figure['png_path']}")
        print(f"  {figure['pdf_path']}")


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
    rows = []
    for run in run_data:
        rows.extend(_sample_reliability_rows(run))
    rows.extend(_event_reliability_rows_from_runs(run_data))
    rows.extend(_aggregate_rows(rows))

    columns = ["subset", "model", "seed", "quantile", "observed_fraction", "hit_count", "sample_count"]
    write_csv(args.output_dir / "reliability_summary.csv", rows, columns)
    figures = _make_figures(rows, args.output_dir, args.fig_dir)
    _print_summary(rows, figures, args.output_dir)


if __name__ == "__main__":
    main()
