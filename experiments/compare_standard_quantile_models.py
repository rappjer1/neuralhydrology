import argparse
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit_extreme_tail import _collect_run
from audit_extreme_tail_event_quantiles import _event_rows_for_run, _summary_rows
from audit_extreme_tail_events import _build_events_for_seed
from evaluate_standard_quantile_cdf import _overall_metrics, _per_basin_rows, _summary_from_rows


QUANTILES = [0.05, 0.1, 0.5, 0.9, 0.95]
SEEDS = [111, 222, 333]
MODEL_ORDER = [
    "classicallstm",
    "quantumlstm_frozen",
    "randompairfeaturelstm",
    "quantumlstm",
]
MODEL_LABELS = {
    "classicallstm": "ClassicalLSTM",
    "quantumlstm_frozen": "Frozen QuantumLSTM",
    "randompairfeaturelstm": "RandomPairFeatureLSTM",
    "quantumlstm": "QuantumLSTM",
}
EXPERIMENT_NAMES = {
    ("classicallstm", 111): "classicallstm_standard_quantile_lastn_seed111",
    ("classicallstm", 222): "classicallstm_standard_quantile_lastn_seed222",
    ("classicallstm", 333): "classicallstm_standard_quantile_lastn_seed333",
    ("quantumlstm_frozen", 111): "quantumlstm_frozen_standard_quantile_seed111",
    ("quantumlstm_frozen", 222): "quantumlstm_frozen_standard_quantile_seed222",
    ("quantumlstm_frozen", 333): "quantumlstm_frozen_standard_quantile_seed333",
    ("randompairfeaturelstm", 111): "randompairfeaturelstm_standard_quantile_seed111",
    ("randompairfeaturelstm", 222): "randompairfeaturelstm_standard_quantile_seed222",
    ("randompairfeaturelstm", 333): "randompairfeaturelstm_standard_quantile_seed333",
    ("quantumlstm", 111): "quantumlstm_standard_quantile_seed111",
    ("quantumlstm", 222): "quantumlstm_standard_quantile_seed222",
    ("quantumlstm", 333): "quantumlstm_standard_quantile_seed333",
}
SUMMARY_METRICS = [
    "median_q50_nse",
    "median_q50_kge",
    "median_q50_mae",
    "mean_pinball",
    "pinball_q005",
    "pinball_q010",
    "pinball_q050",
    "pinball_q090",
    "pinball_q095",
    "q05_q95_coverage",
    "q10_q90_coverage",
    "q05_q95_coverage_error",
    "q10_q90_coverage_error",
    "q05_q95_width",
    "q10_q90_width",
]
EVENT_METRICS = [
    "event_pinball_q050_mean",
    "event_pinball_q090_mean",
    "event_pinball_q095_mean",
    "q50_abs_error_at_peak_mean",
    "upper_miss_q095_rate",
    "q05_q95_width_at_peak_mean",
]


def _latest_run_dir(experiment_name: str, runs_root: Path) -> Path:
    candidates = [
        path for path in runs_root.glob(f"{experiment_name}_*")
        if path.is_dir() and (path / "config.yml").exists()
    ]
    if not candidates:
        raise FileNotFoundError(f"No run directory found for experiment_name={experiment_name}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _run_registry(runs_root: Path) -> list[dict[str, Any]]:
    rows = []
    for seed in SEEDS:
        for model in MODEL_ORDER:
            experiment_name = EXPERIMENT_NAMES[(model, seed)]
            rows.append({
                "model": model,
                "seed": seed,
                "experiment_name": experiment_name,
                "run_dir": _latest_run_dir(experiment_name, runs_root),
            })
    return rows


def _safe_series(values: pd.Series) -> np.ndarray:
    array = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
    return array[np.isfinite(array)]


def _format_mean_std(mean: float, std: float) -> str:
    if not math.isfinite(mean):
        return "nan +/- nan"
    return f"{mean:.6f} +/- {std:.6f}"


def _collect_period(period: str,
                    registry: list[dict[str, Any]],
                    batch_size: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    comparison_rows: list[dict[str, Any]] = []
    per_basin_frames: list[pd.DataFrame] = []
    reliability_rows: list[dict[str, Any]] = []
    all_event_rows: list[dict[str, Any]] = []
    event_summary_rows: list[dict[str, Any]] = []

    for seed in SEEDS:
        seed_runs = []
        seed_registry = [row for row in registry if row["seed"] == seed]
        for entry in seed_registry:
            print(f"collecting {period} seed={seed} model={entry['model']}: {entry['run_dir']}")
            run = _collect_run(entry["run_dir"], period=period, batch_size=batch_size)
            seed_runs.append(run)

            per_basin_rows = _per_basin_rows(run)
            per_basin = pd.DataFrame(per_basin_rows)
            per_basin["run_dir"] = str(entry["run_dir"])
            per_basin_frames.append(per_basin)

            per_basin_summary = _summary_from_rows(per_basin_rows)
            overall = _overall_metrics(run)
            overall_row = dict(overall["summary_rows"][0])
            row = {
                "period": period,
                "seed": seed,
                "model": entry["model"],
                "experiment_name": entry["experiment_name"],
                "run_dir": str(entry["run_dir"]),
                "median_q50_nse": per_basin_summary["median_q50_nse"],
                "median_q50_kge": per_basin_summary["median_q50_kge"],
                "median_q50_mae": per_basin_summary["median_q50_mae"],
            }
            for key, value in overall_row.items():
                if key not in {"model", "seed", "period"}:
                    row[key] = value
            comparison_rows.append(row)
            reliability_rows.extend({
                **rel_row,
                "experiment_name": entry["experiment_name"],
                "run_dir": str(entry["run_dir"]),
            } for rel_row in overall["reliability_rows"])

        events = _build_events_for_seed(run=seed_runs[0],
                                        threshold_types={"basin_p99": 99.0},
                                        min_event_gap=1,
                                        min_event_length=1)
        seed_event_rows: list[dict[str, Any]] = []
        for run in seed_runs:
            seed_event_rows.extend(_event_rows_for_run(run, {seed: events}))
        all_event_rows.extend({**row, "period": period} for row in seed_event_rows)
        for row in _summary_rows(seed_event_rows, QUANTILES):
            event_summary_rows.append({**row, "period": period, "seed": seed})

    return (
        pd.DataFrame(comparison_rows),
        pd.concat(per_basin_frames, ignore_index=True),
        pd.DataFrame(reliability_rows),
        pd.DataFrame(event_summary_rows),
        pd.DataFrame(all_event_rows),
    )


def _plot_cdf(df: pd.DataFrame,
              period: str,
              metric: str,
              title: str,
              xlabel: str,
              output_prefix: Path,
              xlim: tuple[float, float] | None = None) -> list[Path]:
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for model in MODEL_ORDER:
        values = _safe_series(df[(df["period"] == period) & (df["model"] == model)][metric])
        if values.size == 0:
            continue
        x = np.sort(values)
        y = np.arange(1, values.size + 1, dtype=np.float64) / values.size
        ax.plot(x, y, linewidth=2.0, label=MODEL_LABELS[model])
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Empirical CDF")
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    png = output_prefix.with_suffix(".png")
    pdf = output_prefix.with_suffix(".pdf")
    fig.savefig(png, dpi=200)
    fig.savefig(pdf)
    plt.close(fig)
    return [png, pdf]


def _plot_reliability(df: pd.DataFrame, period: str, output_prefix: Path) -> list[Path]:
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    quantiles = np.asarray(QUANTILES, dtype=np.float64)
    ax.plot(quantiles, quantiles, color="black", linestyle="--", linewidth=1.2, label="Ideal")
    period_df = df[df["period"] == period]
    for model in MODEL_ORDER:
        model_df = period_df[period_df["model"] == model]
        means = []
        stds = []
        for quantile in QUANTILES:
            values = _safe_series(model_df[np.isclose(model_df["quantile"], quantile)]["observed_fraction"])
            means.append(float(np.mean(values)) if values.size else math.nan)
            stds.append(float(np.std(values, ddof=1)) if values.size > 1 else 0.0)
        ax.errorbar(quantiles, means, yerr=stds, marker="o", linewidth=2.0, capsize=3,
                    label=MODEL_LABELS[model])
    ax.set_title(f"{period.capitalize()} reliability across seeds")
    ax.set_xlabel("Nominal quantile")
    ax.set_ylabel("Observed fraction <= prediction")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    png = output_prefix.with_suffix(".png")
    pdf = output_prefix.with_suffix(".pdf")
    fig.savefig(png, dpi=200)
    fig.savefig(pdf)
    plt.close(fig)
    return [png, pdf]


def _make_figures(per_basin: pd.DataFrame,
                  reliability: pd.DataFrame,
                  event_rows: pd.DataFrame,
                  fig_dir: Path,
                  periods: list[str]) -> list[Path]:
    generated: list[Path] = []
    for period in periods:
        generated.extend(_plot_cdf(
            per_basin,
            period,
            "q50_nse",
            f"{period.capitalize()} multiseed q50 NSE CDF",
            "q50 NSE",
            fig_dir / "multiseed" / f"cdf_standard_multiseed_q50_nse_all_models_{period}",
            xlim=(-1.0, 1.0),
        ))
        generated.extend(_plot_cdf(
            per_basin,
            period,
            "mean_pinball",
            f"{period.capitalize()} multiseed mean pinball CDF",
            "Mean pinball [QObs(mm/d)]",
            fig_dir / "multiseed" / f"cdf_standard_multiseed_mean_pinball_all_models_{period}",
        ))
        generated.extend(_plot_reliability(
            reliability,
            period,
            fig_dir / "multiseed" / f"reliability_standard_multiseed_{period}_all_models",
        ))
        generated.extend(_plot_cdf(
            event_rows[event_rows["threshold_type"] == "basin_p99"],
            period,
            "event_pinball_q095",
            f"{period.capitalize()} basin-p99 event q95 pinball CDF",
            "Basin-p99 event q95 pinball [QObs(mm/d)]",
            fig_dir / "multiseed" / f"cdf_standard_multiseed_basin_p99_event_q95_pinball_{period}",
        ))
    return generated


def _aggregate_seed_table(df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    rows = []
    for (period, model), group in df.groupby(["period", "model"], sort=False):
        row = {"period": period, "model": model}
        for metric in metrics:
            values = _safe_series(group[metric])
            row[f"{metric}_mean"] = float(np.mean(values)) if values.size else math.nan
            row[f"{metric}_std"] = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def _print_aggregate(title: str, aggregate: pd.DataFrame, metrics: list[str]) -> None:
    print()
    print(title)
    columns = ["period", "model"]
    for metric in metrics:
        columns.append(metric)
    table_rows = []
    for _, row in aggregate.iterrows():
        table_row = {"period": row["period"], "model": row["model"]}
        for metric in metrics:
            table_row[metric] = _format_mean_std(float(row[f"{metric}_mean"]), float(row[f"{metric}_std"]))
        table_rows.append(table_row)
    print(pd.DataFrame(table_rows)[columns].to_string(index=False))


def _print_decisions(comparison: pd.DataFrame, event_summary: pd.DataFrame) -> None:
    print()
    print("decision checks")
    for period in ["validation", "test"]:
        period_df = comparison[comparison["period"] == period]
        best_pinball = period_df.groupby("model")["mean_pinball"].mean().sort_values().index[0]
        print(f"  {period} best aggregate mean_pinball: {best_pinball}")
        frozen = period_df[period_df["model"] == "quantumlstm_frozen"].groupby("model")["mean_pinball"].mean()
        classical = period_df[period_df["model"] == "classicallstm"].groupby("model")["mean_pinball"].mean()
        randompair = period_df[period_df["model"] == "randompairfeaturelstm"].groupby("model")["mean_pinball"].mean()
        trainable = period_df[period_df["model"] == "quantumlstm"].groupby("model")["mean_pinball"].mean()
        if not frozen.empty and not classical.empty:
            print(f"  {period} frozen beats classical aggregate mean_pinball: {float(frozen.iloc[0]) < float(classical.iloc[0])}")
        if not frozen.empty and not randompair.empty:
            print(f"  {period} frozen beats randompair aggregate mean_pinball: {float(frozen.iloc[0]) < float(randompair.iloc[0])}")
        if not trainable.empty and not frozen.empty:
            print(f"  {period} trainable beats frozen aggregate mean_pinball: {float(trainable.iloc[0]) < float(frozen.iloc[0])}")

        period_events = event_summary[(event_summary["period"] == period)
                                      & (event_summary["threshold_type"] == "basin_p99")]
        if not period_events.empty:
            for metric in ["event_pinball_q050_mean", "event_pinball_q090_mean", "event_pinball_q095_mean"]:
                best = period_events.groupby("model")[metric].mean().sort_values().index[0]
                print(f"  {period} best basin-p99 {metric}: {best}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, default=Path("experiments/runs"))
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/results/standard_quantile_quantum"))
    parser.add_argument("--fig-dir", type=Path, default=Path("experiments/figures/standard_quantile_quantum"))
    parser.add_argument("--periods", nargs="+", default=["validation", "test"], choices=["validation", "test"])
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    registry = _run_registry(args.runs_root)
    print("standard quantile multiseed run registry:")
    for row in registry:
        print(f"  seed={row['seed']} model={row['model']} run_dir={row['run_dir']}")

    comparison_frames = []
    per_basin_frames = []
    reliability_frames = []
    event_summary_frames = []
    event_row_frames = []
    for period in args.periods:
        comparison, per_basin, reliability, event_summary, event_rows = _collect_period(
            period=period,
            registry=registry,
            batch_size=args.batch_size,
        )
        comparison_frames.append(comparison)
        per_basin_frames.append(per_basin)
        reliability_frames.append(reliability)
        event_summary_frames.append(event_summary)
        event_row_frames.append(event_rows)

    comparison = pd.concat(comparison_frames, ignore_index=True)
    per_basin = pd.concat(per_basin_frames, ignore_index=True)
    reliability = pd.concat(reliability_frames, ignore_index=True)
    event_summary = pd.concat(event_summary_frames, ignore_index=True)
    event_rows = pd.concat(event_row_frames, ignore_index=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    comparison_path = args.output_dir / "standard_quantile_multiseed_comparison.csv"
    event_path = args.output_dir / "standard_quantile_multiseed_event_comparison.csv"
    comparison.to_csv(comparison_path, index=False)
    event_summary.to_csv(event_path, index=False)

    generated = _make_figures(per_basin, reliability, event_rows, args.fig_dir, args.periods)
    summary = _aggregate_seed_table(comparison, SUMMARY_METRICS)
    event_aggregate = _aggregate_seed_table(event_summary[event_summary["threshold_type"] == "basin_p99"],
                                            EVENT_METRICS)

    print()
    print(f"comparison csv: {comparison_path}")
    print(f"event comparison csv: {event_path}")
    _print_aggregate("aggregate metrics mean +/- std across seeds", summary, SUMMARY_METRICS)
    _print_aggregate("basin-p99 event metrics mean +/- std across seeds", event_aggregate, EVENT_METRICS)
    _print_decisions(comparison, event_summary)
    print()
    print("generated figures:")
    for path in generated:
        print(f"  {path}")


if __name__ == "__main__":
    main()
