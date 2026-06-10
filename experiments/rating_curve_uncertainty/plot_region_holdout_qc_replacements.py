"""Create compact replacement figures for region-holdout rating-curve results."""

from __future__ import annotations

import argparse
import math
import shutil
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SCENARIOS = [
    ("tail_flatten_20", "Flatten 20%"),
    ("tail_amplify_20", "Amplify 20%"),
    ("tail_amplify_50", "Amplify 50%"),
    ("tail_stochastic_moderate", "Stoch. moderate"),
    ("tail_stochastic_strong", "Stoch. strong"),
]
REGIONS = list(range(1, 8))
REGION_LABELS = [f"Region {idx}" for idx in REGIONS]
MODEL_LABELS = {
    "standard_cudalstm_ensemble": "CudaLSTM ensemble",
    "classicallstm_ensemble": "Quantile LSTM ensemble",
}


def read_csv(path: Path, missing: list[str]) -> pd.DataFrame:
    if not path.exists():
        missing.append(str(path))
        return pd.DataFrame()
    return pd.read_csv(path)


def period_to_region(value: Any) -> int | None:
    text = str(value)
    if text.startswith("region") and "_heldout" in text:
        number = text.split("_heldout", 1)[0].replace("region", "")
        if number.isdigit():
            return int(number)
    return None


def scenario_label(scenario: str) -> str:
    return dict(SCENARIOS).get(scenario, scenario)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_figure(fig: plt.Figure, fig_dir: Path, stem: str) -> list[Path]:
    ensure_dir(fig_dir)
    outputs = [fig_dir / f"{stem}.pdf", fig_dir / f"{stem}.png"]
    for path in outputs:
        if path.suffix == ".png":
            fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        else:
            fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return outputs


def heatmap_figure(
    values: np.ndarray,
    title: str,
    cbar_label: str,
    cmap: str,
    fmt: str,
    annotation_suffix: str = "",
    center_zero: bool = True,
) -> plt.Figure:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        vmax = 1.0
        vmin = -1.0 if center_zero else 0.0
    elif center_zero:
        vmax = max(abs(float(np.nanmin(finite))), abs(float(np.nanmax(finite))), 1e-9)
        vmin = -vmax
    else:
        vmin = 0.0
        vmax = max(float(np.nanmax(finite)), 1e-9)
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    image = ax.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_title(title, fontsize=15, pad=12)
    ax.set_xticks(np.arange(len(SCENARIOS)), [label for _, label in SCENARIOS], fontsize=10)
    ax.set_yticks(np.arange(len(REGION_LABELS)), REGION_LABELS, fontsize=11)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            value = values[row, col]
            if not np.isfinite(value):
                text = "NA"
            else:
                text = format(value, fmt) + annotation_suffix
            ax.text(col, row, text, ha="center", va="center", fontsize=10, color="black")
    cbar = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label(cbar_label, fontsize=11)
    cbar.ax.tick_params(labelsize=9, length=0)
    fig.tight_layout()
    return fig


def empty_matrix() -> np.ndarray:
    return np.full((len(REGIONS), len(SCENARIOS)), np.nan, dtype=np.float64)


def ranking_change_matrix(results_dir: Path, missing: list[str]) -> tuple[np.ndarray, np.ndarray]:
    frames = []
    for name in ["ranking_changes.csv", "event_ranking_changes.csv"]:
        frame = read_csv(results_dir / name, missing)
        if not frame.empty:
            frames.append(frame)
    if not frames:
        return empty_matrix(), empty_matrix()
    df = pd.concat(frames, ignore_index=True)
    df["region"] = df["period"].map(period_to_region)
    df = df[df["region"].isin(REGIONS) & df["scenario"].isin([name for name, _ in SCENARIOS])]
    df["best_changed_bool"] = df["best_changed"].astype(str).str.lower().isin(["true", "1", "yes"])
    metric_keys = ["region", "scenario", "realization", "metric"]
    checked = df.groupby(metric_keys, dropna=False)["best_changed_bool"].max().reset_index()
    values = empty_matrix()
    counts = np.zeros_like(values)
    for r_idx, region in enumerate(REGIONS):
        for c_idx, (scenario, _) in enumerate(SCENARIOS):
            subset = checked[(checked["region"] == region) & (checked["scenario"] == scenario)]
            if subset.empty:
                continue
            changed = int(subset["best_changed_bool"].sum())
            total = int(len(subset))
            values[r_idx, c_idx] = changed / total if total else math.nan
            counts[r_idx, c_idx] = total
    return values, counts


def summary_matrix(
    path: Path,
    metric: str,
    value_column: str,
    missing: list[str],
) -> np.ndarray:
    df = read_csv(path, missing)
    values = empty_matrix()
    if df.empty:
        return values
    df["region"] = df["period"].map(period_to_region)
    df = df[
        df["region"].isin(REGIONS)
        & df["scenario"].isin([name for name, _ in SCENARIOS])
        & (df["metric"] == metric)
    ]
    for r_idx, region in enumerate(REGIONS):
        for c_idx, (scenario, _) in enumerate(SCENARIOS):
            subset = df[(df["region"] == region) & (df["scenario"] == scenario)]
            if subset.empty:
                continue
            values[r_idx, c_idx] = float(pd.to_numeric(subset[value_column], errors="coerce").median())
    return values


def deltas_matrix(
    path: Path,
    metric: str,
    missing: list[str],
    model: str | None = None,
) -> np.ndarray:
    df = read_csv(path, missing)
    values = empty_matrix()
    if df.empty:
        return values
    df["region"] = df["period"].map(period_to_region)
    df = df[
        df["region"].isin(REGIONS)
        & df["scenario"].isin([name for name, _ in SCENARIOS])
        & (df["metric"] == metric)
    ]
    if model is not None and "model" in df.columns:
        df = df[df["model"] == model]
    for r_idx, region in enumerate(REGIONS):
        for c_idx, (scenario, _) in enumerate(SCENARIOS):
            subset = df[(df["region"] == region) & (df["scenario"] == scenario)]
            if subset.empty:
                continue
            values[r_idx, c_idx] = float(pd.to_numeric(subset["delta"], errors="coerce").median())
    return values


def baseline_nse_figure(baseline_csv: Path, missing: list[str]) -> plt.Figure | None:
    df = read_csv(baseline_csv, missing)
    if df.empty:
        return None
    df = df[
        (df["seed"].astype(str) == "ensemble")
        & df["model_name"].isin(["standard_cudalstm_ensemble", "classicallstm_ensemble"])
    ].copy()
    if df.empty:
        return None
    df["model_label"] = df["model_name"].map(MODEL_LABELS)
    width = 0.34
    x = np.arange(len(REGIONS), dtype=np.float64)
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    colors = {
        "CudaLSTM ensemble": "#4C78A8",
        "Quantile LSTM ensemble": "#72B7B2",
    }
    for offset, label in [(-width / 2, "CudaLSTM ensemble"), (width / 2, "Quantile LSTM ensemble")]:
        values = []
        for region in REGIONS:
            subset = df[(df["region"] == region) & (df["model_label"] == label)]
            values.append(float(subset["nse"].iloc[0]) if not subset.empty else np.nan)
        ax.bar(x + offset, values, width=width, label=label, color=colors[label], edgecolor="white", linewidth=0.8)
    ax.set_title("Held-out baseline NSE by region", fontsize=15, pad=12)
    ax.set_ylabel("q50 NSE", fontsize=12)
    ax.set_xticks(x, REGION_LABELS, fontsize=10)
    ax.tick_params(axis="y", labelsize=10, length=0)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, max(0.85, float(pd.to_numeric(df["nse"], errors="coerce").max()) + 0.05))
    ax.legend(frameon=False, fontsize=10, loc="upper left", ncol=1)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    return fig


def optional_event_summary_figure(results_dir: Path, missing: list[str]) -> plt.Figure | None:
    peak = deltas_matrix(
        results_dir / "event_sensitivity_deltas.csv",
        "q50_abs_error_at_peak_mean",
        missing,
        model="classicallstm_ensemble",
    )
    pinball = deltas_matrix(
        results_dir / "event_sensitivity_deltas.csv",
        "event_pinball_q095_mean",
        missing,
        model="classicallstm_ensemble",
    )
    if not np.isfinite(peak).any() or not np.isfinite(pinball).any():
        return None
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), constrained_layout=True)
    panels = [
        (axes[0], peak, "A. Peak q50 error shift", "mm/day", "RdBu_r"),
        (axes[1], pinball, "B. q95 event pinball shift", "pinball", "RdBu_r"),
    ]
    for ax, values, title, cbar_label, cmap in panels:
        finite = values[np.isfinite(values)]
        vmax = max(abs(float(np.nanmin(finite))), abs(float(np.nanmax(finite))), 1e-9)
        image = ax.imshow(values, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_title(title, fontsize=13, pad=10)
        ax.set_xticks(np.arange(len(SCENARIOS)), [label for _, label in SCENARIOS], fontsize=9, rotation=25, ha="right")
        ax.set_yticks(np.arange(len(REGION_LABELS)), REGION_LABELS, fontsize=10)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for row in range(values.shape[0]):
            for col in range(values.shape[1]):
                value = values[row, col]
                text = "NA" if not np.isfinite(value) else f"{value:.2f}"
                ax.text(col, row, text, ha="center", va="center", fontsize=8.5, color="black")
        cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.02)
        cbar.set_label(cbar_label, fontsize=10)
        cbar.ax.tick_params(labelsize=8, length=0)
    return fig


def copy_to_overleaf(paths: list[Path], overleaf_dir: Path) -> None:
    ensure_dir(overleaf_dir)
    for path in paths:
        shutil.copy2(path, overleaf_dir / path.name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--baseline-csv", type=Path, required=True)
    parser.add_argument("--fig-dir", type=Path, required=True)
    parser.add_argument("--copy-to-overleaf", action="store_true")
    parser.add_argument(
        "--overleaf-fig-dir",
        type=Path,
        default=Path("overleaf_rating_curve_uncertainty_multimodel_clean/figures"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = args.results_dir.resolve()
    baseline_csv = args.baseline_csv.resolve()
    fig_dir = args.fig_dir.resolve()
    missing: list[str] = []
    generated: list[Path] = []

    ranking_values, ranking_counts = ranking_change_matrix(results_dir, missing)
    fig = heatmap_figure(
        ranking_values,
        "Best-model ranking changes by held-out region",
        "Fraction changed",
        "Blues",
        ".2f",
        center_zero=False,
    )
    generated.extend(save_figure(fig, fig_dir, "region_holdout_ranking_change_by_region_scenario"))

    peak_values = summary_matrix(
        results_dir / "event_sensitivity_summary.csv",
        "q50_abs_error_at_peak_mean",
        "median_delta",
        missing,
    )
    fig = heatmap_figure(
        peak_values,
        "Median peak q50 absolute-error shift",
        "mm/day",
        "RdBu_r",
        ".2f",
    )
    generated.extend(save_figure(fig, fig_dir, "region_holdout_metric_shift_heatmap_peak_error"))

    nse_values = summary_matrix(
        results_dir / "metric_sensitivity_summary.csv",
        "q50_nse",
        "median_delta",
        missing,
    )
    fig = heatmap_figure(
        nse_values,
        "Median q50 NSE shift",
        "NSE shift",
        "RdBu_r",
        ".2f",
    )
    generated.extend(save_figure(fig, fig_dir, "region_holdout_metric_shift_heatmap_q50_nse"))

    baseline_fig = baseline_nse_figure(baseline_csv, missing)
    if baseline_fig is not None:
        generated.extend(save_figure(baseline_fig, fig_dir, "region_holdout_baseline_nse_by_region"))

    optional_fig = optional_event_summary_figure(results_dir, missing)
    if optional_fig is not None:
        generated.extend(save_figure(optional_fig, fig_dir, "region_holdout_event_sensitivity_summary"))

    if args.copy_to_overleaf:
        copy_to_overleaf(generated, args.overleaf_fig_dir.resolve())

    print("generated replacement figures:")
    for path in generated:
        print(f"  {path}")
    if missing:
        unique_missing = sorted(set(missing))
        print("missing input CSVs:")
        for path in unique_missing:
            print(f"  {path}")
    else:
        print("missing input CSVs: none")
    finite_ranking = ranking_values[np.isfinite(ranking_values)]
    if finite_ranking.size:
        print(f"ranking change fraction range: {float(np.min(finite_ranking)):.3f} to {float(np.max(finite_ranking)):.3f}")
    checked = ranking_counts[np.isfinite(ranking_values)]
    if checked.size:
        print(f"ranking checked count range: {int(np.min(checked))} to {int(np.max(checked))}")


if __name__ == "__main__":
    main()
