from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_RESULTS_DIR = Path("experiments/results/rating_curve_uncertainty")
DEFAULT_FIGURE_DIR = Path("experiments/figures/rating_curve_uncertainty")


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, dtype={"basin_id": str})


def _read_first_existing(paths: list[Path]) -> pd.DataFrame:
    for path in paths:
        if path.exists():
            return _read_csv(path)
    return pd.DataFrame()


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


def _finite(values: Iterable[float]) -> np.ndarray:
    array = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=np.float64)
    return array[np.isfinite(array)]


def _cdf(values: Iterable[float]) -> tuple[np.ndarray, np.ndarray]:
    x = np.sort(_finite(values))
    if x.size == 0:
        return x, x
    y = np.arange(1, x.size + 1, dtype=np.float64) / x.size
    return x, y


def _save(fig: plt.Figure, path_stem: Path, generated: list[dict[str, str]], description: str) -> None:
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    png = path_stem.with_suffix(".png")
    pdf = path_stem.with_suffix(".pdf")
    fig.tight_layout()
    fig.savefig(png, dpi=200)
    fig.savefig(pdf)
    plt.close(fig)
    generated.append({
        "figure": path_stem.name,
        "png_path": str(png),
        "pdf_path": str(pdf),
        "description": description,
    })


def _plot_hydrographs(examples: pd.DataFrame, fig_dir: Path, generated: list[dict[str, str]], max_plots: int) -> None:
    if examples.empty:
        return
    df = examples.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    scenarios = [scenario for scenario in sorted(df["scenario"].dropna().unique()) if scenario != "original"]
    plotted = 0
    for scenario in scenarios:
        scenario_df = df[df["scenario"].eq(scenario)]
        for basin in sorted(scenario_df["basin_id"].dropna().unique()):
            basin_df = scenario_df[scenario_df["basin_id"].eq(basin)].sort_values("date")
            if basin_df.empty:
                continue
            peak_idx = pd.to_numeric(basin_df["perturbed"], errors="coerce").idxmax()
            peak_date = basin_df.loc[peak_idx, "date"]
            if pd.notna(peak_date):
                window = basin_df[(basin_df["date"] >= peak_date - pd.Timedelta(days=60)) &
                                  (basin_df["date"] <= peak_date + pd.Timedelta(days=60))]
                if len(window) >= 10:
                    basin_df = window
            fig, ax = plt.subplots(figsize=(9.0, 4.8))
            ax.plot(basin_df["date"], basin_df["original"], color="black", linewidth=1.7, label="Original")
            ax.plot(basin_df["date"], basin_df["perturbed"], linewidth=1.7, label=scenario)
            ax.set_title(f"{basin} {scenario} high-flow target perturbation")
            ax.set_xlabel("Date")
            ax.set_ylabel("QObs(mm/d)")
            ax.grid(True, alpha=0.25)
            ax.legend()
            _save(fig, fig_dir / "hydrograph_examples" / f"hydrograph_{_slug(scenario)}_{_slug(basin)}",
                  generated, "Original vs perturbed hydrograph around selected high-flow period.")
            plotted += 1
            if plotted >= max_plots:
                return


def _plot_flow_duration(examples: pd.DataFrame, fig_dir: Path, generated: list[dict[str, str]]) -> None:
    if examples.empty:
        return
    for (period, scenario), group in examples.groupby(["period", "scenario"], dropna=False):
        if scenario == "original":
            continue
        original = np.sort(_finite(group["original"]))[::-1]
        perturbed = np.sort(_finite(group["perturbed"]))[::-1]
        if original.size == 0 or perturbed.size == 0:
            continue
        exceed_original = np.arange(1, original.size + 1, dtype=np.float64) / (original.size + 1)
        exceed_perturbed = np.arange(1, perturbed.size + 1, dtype=np.float64) / (perturbed.size + 1)
        fig, ax = plt.subplots(figsize=(7.2, 4.8))
        ax.plot(exceed_original, original, color="black", linewidth=1.8, label="Original")
        ax.plot(exceed_perturbed, perturbed, linewidth=1.8, label=scenario)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{period} flow-duration examples: {scenario}")
        ax.set_xlabel("Exceedance probability")
        ax.set_ylabel("QObs(mm/d)")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend()
        _save(fig, fig_dir / "flow_duration" / f"fdc_{_slug(period)}_{_slug(scenario)}",
              generated, "Flow-duration curve for selected example basins.")


def _per_basin_shift_rows(per_basin: pd.DataFrame) -> pd.DataFrame:
    if per_basin.empty or "original" not in set(per_basin.get("scenario", [])):
        return pd.DataFrame()
    metrics = [
        "q50_nse",
        "q50_mae",
        "mean_pinball",
        "basin_p99_peak_q50_abs_error",
        "q95_upper_miss_rate",
    ]
    metrics = [metric for metric in metrics if metric in per_basin.columns]
    derived_columns = []
    for metric in metrics:
        derived_columns.extend([f"{metric}_original", f"{metric}_delta_from_original"])
    per_basin = per_basin.drop(columns=[column for column in derived_columns if column in per_basin.columns])
    keys = ["period", "run_label", "basin_id"]
    original = per_basin[per_basin["scenario"].eq("original")][keys + metrics].copy()
    original = original.rename(columns={metric: f"{metric}_original" for metric in metrics})
    perturbed = per_basin[~per_basin["scenario"].eq("original")].copy()
    merged = perturbed.merge(original, on=keys, how="left")
    rows = []
    for metric in metrics:
        current = pd.to_numeric(merged[metric], errors="coerce")
        base = pd.to_numeric(merged[f"{metric}_original"], errors="coerce")
        valid = np.isfinite(current) & np.isfinite(base)
        metric_rows = merged.loc[valid, ["period", "scenario", "realization", "run_label", "model", "seed", "basin_id"]].copy()
        metric_rows["metric"] = metric
        metric_rows["delta"] = current[valid].to_numpy(dtype=np.float64) - base[valid].to_numpy(dtype=np.float64)
        rows.append(metric_rows)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _plot_shift_cdfs(per_basin: pd.DataFrame, fig_dir: Path, generated: list[dict[str, str]]) -> None:
    shifts = _per_basin_shift_rows(per_basin)
    if shifts.empty:
        return
    for metric in sorted(shifts["metric"].unique()):
        fig, ax = plt.subplots(figsize=(7.4, 4.8))
        plotted = False
        for scenario in sorted(shifts["scenario"].dropna().unique()):
            values = shifts[(shifts["metric"].eq(metric)) & (shifts["scenario"].eq(scenario))]["delta"]
            x, y = _cdf(values)
            if x.size == 0:
                continue
            ax.plot(x, y, linewidth=1.8, label=scenario)
            plotted = True
        if not plotted:
            plt.close(fig)
            continue
        ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
        ax.set_title(f"Per-basin metric shifts: {metric}")
        ax.set_xlabel("Perturbed target metric - original target metric")
        ax.set_ylabel("Empirical CDF")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
        _save(fig, fig_dir / "metric_shift_cdfs" / f"cdf_per_basin_shift_{_slug(metric)}",
              generated, "CDF of per-basin metric shifts under perturbed targets.")


def _plot_reliability(reliability: pd.DataFrame, fig_dir: Path, generated: list[dict[str, str]]) -> None:
    if reliability.empty:
        return
    for (period, scenario), group in reliability.groupby(["period", "scenario"], dropna=False):
        fig, ax = plt.subplots(figsize=(6.2, 5.0))
        ax.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1.0, label="Ideal")
        plotted = False
        for model in sorted(group["model"].dropna().unique()):
            model_group = group[group["model"].eq(model)]
            rows = []
            for quantile, q_group in model_group.groupby("quantile", dropna=False):
                rows.append((float(quantile), np.nanmean(pd.to_numeric(q_group["observed_fraction"], errors="coerce"))))
            rows = sorted(rows)
            if len(rows) < 2:
                continue
            ax.plot([row[0] for row in rows], [row[1] for row in rows], marker="o", linewidth=1.7, label=model)
            plotted = True
        if not plotted:
            plt.close(fig)
            continue
        ax.set_title(f"{period} reliability under {scenario}")
        ax.set_xlabel("Nominal quantile")
        ax.set_ylabel("Observed fraction <= prediction")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
        _save(fig, fig_dir / "reliability" / f"reliability_{_slug(period)}_{_slug(scenario)}",
              generated, "Reliability curve under original or perturbed targets.")


def _plot_combined_reliability(reliability: pd.DataFrame, fig_dir: Path, generated: list[dict[str, str]]) -> None:
    if reliability.empty:
        return
    wanted = ["original", "tail_amplify_20", "tail_amplify_50"]
    for period in sorted(reliability["period"].dropna().unique()):
        period_df = reliability[reliability["period"].eq(period)]
        for model in sorted(period_df["model"].dropna().unique()):
            model_df = period_df[period_df["model"].eq(model)]
            if model_df["quantile"].nunique() < 2:
                continue
            fig, ax = plt.subplots(figsize=(6.4, 5.0))
            ax.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1.0, label="Ideal")
            plotted = False
            for scenario in wanted:
                scenario_df = model_df[model_df["scenario"].eq(scenario)]
                if scenario_df.empty:
                    continue
                rows = []
                for quantile, q_group in scenario_df.groupby("quantile", dropna=False):
                    rows.append((float(quantile), np.nanmean(pd.to_numeric(q_group["observed_fraction"], errors="coerce"))))
                rows = sorted(rows)
                if len(rows) < 2:
                    continue
                ax.plot([row[0] for row in rows], [row[1] for row in rows], marker="o", linewidth=1.7,
                        label=scenario)
                plotted = True
            if not plotted:
                plt.close(fig)
                continue
            ax.set_title(f"{period} reliability: {model}")
            ax.set_xlabel("Nominal quantile")
            ax.set_ylabel("Observed fraction <= prediction")
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 1.0)
            ax.grid(True, alpha=0.25)
            ax.legend(fontsize=8)
            _save(fig, fig_dir / "reliability" / f"reliability_combined_{_slug(period)}_{_slug(model)}",
                  generated, "Reliability curves under original, tail_amplify_20, and tail_amplify_50.")


def _plot_event_cdfs(events: pd.DataFrame, fig_dir: Path, generated: list[dict[str, str]]) -> None:
    if events.empty:
        return
    metrics = ["q50_abs_error_at_peak", "event_pinball_q050", "event_pinball_q090", "event_pinball_q095"]
    for metric in [metric for metric in metrics if metric in events.columns]:
        fig, ax = plt.subplots(figsize=(7.4, 4.8))
        plotted = False
        for scenario in sorted(events["scenario"].dropna().unique()):
            x, y = _cdf(events[events["scenario"].eq(scenario)][metric])
            if x.size == 0:
                continue
            ax.plot(x, y, linewidth=1.7, label=scenario)
            plotted = True
        if not plotted:
            plt.close(fig)
            continue
        ax.set_title(f"Event-level CDF: {metric}")
        ax.set_xlabel(metric)
        ax.set_ylabel("Empirical CDF")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
        _save(fig, fig_dir / "event_cdfs" / f"cdf_event_{_slug(metric)}",
              generated, "Event-level metric CDF under original and perturbed targets.")


def _plot_ranking_changes(ranking: pd.DataFrame, fig_dir: Path, generated: list[dict[str, str]]) -> None:
    if ranking.empty:
        return
    metrics = [metric for metric in ["mean_pinball", "q50_nse", "q50_mae"] if metric in set(ranking["metric"])]
    for metric in metrics:
        subset = ranking[ranking["metric"].eq(metric)].copy()
        subset["rank_delta"] = pd.to_numeric(subset["rank_delta"], errors="coerce")
        if subset.empty:
            continue
        labels = [f"{row.scenario}\n{row.run_label}" for row in subset.itertuples()]
        values = subset["rank_delta"].to_numpy(dtype=np.float64)
        fig, ax = plt.subplots(figsize=(max(7.4, 0.35 * len(labels)), 4.8))
        ax.bar(np.arange(len(labels)), values)
        ax.axhline(0.0, color="black", linewidth=1.0)
        ax.set_title(f"Model rank movement: {metric}")
        ax.set_ylabel("Perturbed rank - original rank")
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=75, ha="right", fontsize=8)
        ax.grid(True, axis="y", alpha=0.25)
        _save(fig, fig_dir / "ranking" / f"ranking_changes_{_slug(metric)}",
              generated, "Model rank movement under perturbed targets.")


def _plot_ranking_heatmap(ranking: pd.DataFrame, fig_dir: Path, generated: list[dict[str, str]]) -> None:
    if ranking.empty:
        return
    heat = ranking.copy()
    heat["best_changed"] = heat["best_changed"].astype(str).str.lower().isin(["true", "1"])
    if "run_label" in heat.columns:
        heat = heat.groupby(["period", "scenario", "metric"], as_index=False)["best_changed"].any()
    if heat.empty:
        return
    heat["row"] = heat["period"].astype(str) + " / " + heat["scenario"].astype(str)
    table = heat.pivot_table(index="row", columns="metric", values="best_changed", aggfunc="max", fill_value=False)
    if table.empty:
        return
    fig, ax = plt.subplots(figsize=(max(7.4, 0.45 * table.shape[1]), max(4.8, 0.35 * table.shape[0])))
    image = ax.imshow(table.astype(float).to_numpy(), aspect="auto", cmap="Reds", vmin=0.0, vmax=1.0)
    ax.set_title("Ranking-change heatmap")
    ax.set_xticks(np.arange(table.shape[1]))
    ax.set_xticklabels(table.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(np.arange(table.shape[0]))
    ax.set_yticklabels(table.index, fontsize=8)
    ax.set_xlabel("Metric")
    ax.set_ylabel("Period / scenario")
    fig.colorbar(image, ax=ax, label="Best model changed")
    _save(fig, fig_dir / "ranking" / "ranking_change_heatmap",
          generated, "Heatmap showing whether best-model rankings changed by scenario and metric.")


def _plot_multiplier_distribution(perturbation: pd.DataFrame, fig_dir: Path, generated: list[dict[str, str]]) -> None:
    if perturbation.empty:
        return
    ratio_cols = [col for col in ["p95_ratio", "p99_ratio", "max_ratio"] if col in perturbation.columns]
    if not ratio_cols:
        return
    df = perturbation[~perturbation["scenario"].eq("original")].copy()
    if df.empty:
        return
    labels = []
    data = []
    for scenario in sorted(df["scenario"].dropna().unique()):
        scenario_df = df[df["scenario"].eq(scenario)]
        for col in ratio_cols:
            values = _finite(scenario_df[col])
            if values.size == 0:
                continue
            labels.append(f"{scenario}\n{col.replace('_ratio', '')}")
            data.append(values)
    if not data:
        return
    fig, ax = plt.subplots(figsize=(max(8.5, 0.42 * len(data)), 5.0))
    ax.boxplot(data, labels=labels, showfliers=False)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_title("Scenario multiplier distribution by flow percentile")
    ax.set_ylabel("Perturbed / original flow")
    ax.tick_params(axis="x", labelrotation=75, labelsize=8)
    ax.grid(True, axis="y", alpha=0.25)
    _save(fig, fig_dir / "perturbation" / "scenario_multiplier_distribution_by_percentile",
          generated, "Distribution of scenario multipliers at p95, p99, and basin maximum.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--figure-dir", "--fig-dir", dest="figure_dir", type=Path, default=DEFAULT_FIGURE_DIR)
    parser.add_argument("--max-hydrograph-plots", type=int, default=6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = args.input_dir or args.results_dir
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    generated: list[dict[str, str]] = []

    examples = _read_csv(results_dir / "hydrograph_examples.csv")
    per_basin = _read_first_existing([
        results_dir / "per_basin_metric_sensitivity.csv",
        results_dir / "per_basin_metrics.csv",
    ])
    reliability = _read_csv(results_dir / "reliability.csv")
    events = _read_first_existing([
        results_dir / "event_metric_sensitivity.csv",
        results_dir / "event_metrics.csv",
    ])
    ranking = _read_csv(results_dir / "ranking_changes.csv")
    ranking_sensitivity = _read_first_existing([
        results_dir / "ranking_sensitivity.csv",
        results_dir / "ranking_changes.csv",
    ])
    perturbation = _read_first_existing([
        results_dir / "perturbation_audit_full.csv",
        results_dir / "perturbation_summary.csv",
    ])

    _plot_hydrographs(examples, args.figure_dir, generated, args.max_hydrograph_plots)
    _plot_flow_duration(examples, args.figure_dir, generated)
    _plot_shift_cdfs(per_basin, args.figure_dir, generated)
    _plot_reliability(reliability, args.figure_dir, generated)
    _plot_combined_reliability(reliability, args.figure_dir, generated)
    _plot_event_cdfs(events, args.figure_dir, generated)
    _plot_ranking_changes(ranking, args.figure_dir, generated)
    _plot_ranking_heatmap(ranking_sensitivity, args.figure_dir, generated)
    _plot_multiplier_distribution(perturbation, args.figure_dir, generated)

    index = pd.DataFrame(generated)
    index.to_csv(args.figure_dir / "figure_index.csv", index=False)
    print(f"wrote {len(generated)} figures under {args.figure_dir}")


if __name__ == "__main__":
    main()
