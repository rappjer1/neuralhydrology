from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm


REGION_ORDER = [f"Region {idx}" for idx in range(1, 8)]
SCENARIO_ORDER = [
    "tail_flatten_20",
    "tail_amplify_20",
    "tail_amplify_50",
    "tail_stochastic_moderate",
    "tail_stochastic_strong",
]
SCENARIO_LABELS = {
    "tail_flatten_20": "flatten 20%",
    "tail_amplify_20": "amplify 20%",
    "tail_amplify_50": "amplify 50%",
    "tail_stochastic_moderate": "stoch. moderate",
    "tail_stochastic_strong": "stoch. strong",
}


def _save(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(stem.with_suffix(".png"), dpi=220)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)


def _plot_rows(df: pd.DataFrame, model: str, period: str) -> pd.DataFrame:
    selected = df[df["model"].astype(str).eq(model) & df["period"].astype(str).eq(period)].copy()
    deterministic = selected[
        ~selected["scenario"].astype(str).str.contains("stochastic", case=False, na=False)
        & selected["summary_type"].astype(str).eq("realization")
    ]
    stochastic = selected[selected["summary_type"].astype(str).eq("stochastic_aggregate")]
    combined = pd.concat([deterministic, stochastic], ignore_index=True)
    combined = combined[combined["scenario"].astype(str).isin(SCENARIO_ORDER)].copy()
    return combined


def _matrix(df: pd.DataFrame, metric: str) -> np.ndarray:
    matrix = np.full((len(REGION_ORDER), len(SCENARIO_ORDER)), np.nan, dtype=float)
    for row_idx, region in enumerate(REGION_ORDER):
        for col_idx, scenario in enumerate(SCENARIO_ORDER):
            rows = df[df["region"].astype(str).eq(region) & df["scenario"].astype(str).eq(scenario)]
            if not rows.empty and metric in rows:
                values = pd.to_numeric(rows[metric], errors="coerce").dropna()
                if not values.empty:
                    matrix[row_idx, col_idx] = float(values.iloc[0])
    return matrix


def _heatmap(df: pd.DataFrame, metric: str, title: str, colorbar: str, path: Path) -> None:
    matrix = _matrix(df, metric)
    finite = matrix[np.isfinite(matrix)]
    vmax = float(np.max(np.abs(finite))) if finite.size else 1.0
    vmax = max(vmax, 1.0e-9)
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    image = ax.imshow(matrix, cmap="coolwarm", norm=TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax), aspect="auto")
    ax.set_title(title)
    ax.set_xticks(np.arange(len(SCENARIO_ORDER)))
    ax.set_xticklabels([SCENARIO_LABELS[value] for value in SCENARIO_ORDER], rotation=35, ha="right")
    ax.set_yticks(np.arange(len(REGION_ORDER)))
    ax.set_yticklabels(REGION_ORDER)
    for row_idx in range(matrix.shape[0]):
        for col_idx in range(matrix.shape[1]):
            value = matrix[row_idx, col_idx]
            if not math.isfinite(value):
                continue
            text_color = "white" if abs(value) > 0.55 * vmax else "black"
            ax.text(col_idx, row_idx, f"{value:.2f}", ha="center", va="center", fontsize=8, color=text_color)
    fig.colorbar(image, ax=ax, label=colorbar)
    _save(fig, path)


def _bar(df: pd.DataFrame, metric: str, title: str, ylabel: str, path: Path) -> None:
    matrix = _matrix(df, metric)
    x = np.arange(len(REGION_ORDER))
    width = 0.14
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    for idx, scenario in enumerate(SCENARIO_ORDER):
        ax.bar(x + (idx - 2) * width, matrix[:, idx], width=width, label=SCENARIO_LABELS[scenario])
    ax.axhline(0.0, color="0.2", linewidth=0.9)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(REGION_ORDER)
    ax.legend(frameon=False, ncols=2, fontsize=8)
    _save(fig, path)


def _basin_counts(input_dir: Path, fig_dir: Path) -> None:
    counts = pd.read_csv(input_dir / "regional_basin_counts.csv")
    rows = counts[counts["level"].astype(str).eq("region")].copy()
    rows["region"] = pd.Categorical(rows["region"], categories=REGION_ORDER, ordered=True)
    rows = rows.sort_values("region")
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.bar(rows["region"].astype(str), rows["n_basins"].astype(int), color="#4c78a8")
    ax.set_title("CAMELS basins by Feng-style region")
    ax.set_ylabel("Basin count")
    ax.set_xlabel("")
    for idx, value in enumerate(rows["n_basins"].astype(int)):
        ax.text(idx, value, str(value), ha="center", va="bottom", fontsize=9)
    _save(fig, fig_dir / "regional_basin_counts")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("experiments/results/rating_curve_uncertainty/full_eval_ensemble"))
    parser.add_argument("--fig-dir", type=Path, default=Path("experiments/figures/rating_curve_uncertainty/full_eval_ensemble/regional"))
    parser.add_argument("--period", default="test", choices=["validation", "test"])
    parser.add_argument("--model", default="classicallstm_ensemble")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    event_rows = pd.read_csv(args.input_dir / "regional_event_sensitivity_summary.csv")
    plot_rows = _plot_rows(event_rows, args.model, args.period)
    _heatmap(
        plot_rows,
        "median_q95_event_pinball_shift",
        f"{args.period} q95 event pinball shift ({args.model})",
        "Median delta (mm/d)",
        args.fig_dir / "regional_heatmap_q95_event_pinball_shift",
    )
    _heatmap(
        plot_rows,
        "median_peak_q50_error_shift",
        f"{args.period} peak q50 error shift ({args.model})",
        "Median delta (mm/d)",
        args.fig_dir / "regional_heatmap_peak_q50_error_shift",
    )
    _bar(
        plot_rows,
        "median_q95_event_pinball_shift",
        f"{args.period} q95 event pinball shift by region ({args.model})",
        "Median delta (mm/d)",
        args.fig_dir / "regional_bar_q95_event_pinball_shift_by_region",
    )
    _bar(
        plot_rows,
        "median_peak_q50_error_shift",
        f"{args.period} peak q50 error shift by region ({args.model})",
        "Median delta (mm/d)",
        args.fig_dir / "regional_bar_peak_q50_error_shift_by_region",
    )
    _basin_counts(args.input_dir, args.fig_dir)
    print(f"wrote regional figures under {args.fig_dir}")


if __name__ == "__main__":
    main()
