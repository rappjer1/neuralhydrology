"""Generate dMG-aligned baseline and perturbation bar charts for the manuscript."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASELINE_FALLBACK = {
    "dmg_lstm_ensemble": {
        "NSE": 0.794088,
        "KGE": 0.860328,
        "MAE": 0.603886,
        "RMSE": 1.848689,
        "Median basin NSE": 0.711622,
    },
    "dhbv_ensemble": {
        "NSE": 0.802359,
        "KGE": 0.806314,
        "MAE": 0.595311,
        "RMSE": 1.811179,
        "Median basin NSE": 0.722240,
    },
}

PERTURBATION_VALUES = {
    "dMG LSTM ensemble": {
        "MAE shift": [-0.02, 0.05, 0.13, 0.03],
        "Event peak-error shift": [-2.52, 3.17, 8.26, 0.86],
    },
    "dHBV ensemble": {
        "MAE shift": [-0.03, 0.05, 0.14, 0.02],
        "Event peak-error shift": [-2.58, 3.32, 8.53, 0.87],
    },
}

MODEL_LABELS = {
    "dmg_lstm_ensemble": "dMG LSTM ensemble",
    "dhbv_ensemble": "dHBV ensemble",
}
MODEL_ORDER = ["dmg_lstm_ensemble", "dhbv_ensemble"]
COLORS = {
    "dMG LSTM ensemble": "#4C78A8",
    "dHBV ensemble": "#72B7B2",
}


def load_baseline_values(path: Path) -> dict[str, dict[str, float]]:
    if not path.exists():
        return BASELINE_FALLBACK
    df = pd.read_csv(path)
    values: dict[str, dict[str, float]] = {}
    for model in MODEL_ORDER:
        subset = df[(df["model_name"] == model) & (df["seed"].astype(str) == "ensemble")]
        if subset.empty:
            return BASELINE_FALLBACK
        row = subset.iloc[0]
        values[model] = {
            "NSE": float(row["aggregate_nse"]),
            "KGE": float(row["aggregate_kge"]),
            "MAE": float(row["aggregate_mae"]),
            "RMSE": float(row["aggregate_rmse"]),
            "Median basin NSE": float(row["median_per_basin_nse"]),
        }
    return values


def annotate_bars(ax: plt.Axes, bars: Any, y_offset: float) -> None:
    for bar in bars:
        height = float(bar.get_height())
        va = "bottom" if height >= 0 else "top"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + (y_offset if height >= 0 else -y_offset),
            f"{height:.2f}",
            ha="center",
            va=va,
            fontsize=9,
        )


def style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.tick_params(axis="both", length=0, labelsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [output_dir / f"{stem}.pdf", output_dir / f"{stem}.png"]
    for path in outputs:
        if path.suffix == ".png":
            fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        else:
            fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return outputs


def make_baseline_figure(values: dict[str, dict[str, float]]) -> plt.Figure:
    unitless = ["NSE", "KGE", "Median basin NSE"]
    errors = ["MAE", "RMSE"]
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 7.2), sharex=False)
    panels = [
        (axes[0], unitless, "A. Unitless scores", "Score", (0.0, 1.02), 0.02),
        (axes[1], errors, "B. Error metrics", "mm/day", (0.0, 2.05), 0.03),
    ]
    width = 0.34
    for ax, metrics, title, ylabel, ylim, offset in panels:
        x = np.arange(len(metrics), dtype=np.float64)
        for idx, model in enumerate(MODEL_ORDER):
            label = MODEL_LABELS[model]
            heights = [values[model][metric] for metric in metrics]
            bars = ax.bar(
                x + (idx - 0.5) * width,
                heights,
                width=width,
                label=label,
                color=COLORS[label],
                edgecolor="white",
                linewidth=0.8,
            )
            annotate_bars(ax, bars, offset)
        ax.set_title(title, fontsize=13, loc="left", pad=8)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_xticks(x, metrics, fontsize=10)
        ax.set_ylim(*ylim)
        style_axis(ax)
    axes[0].legend(frameon=False, ncol=2, fontsize=10, loc="upper left")
    fig.suptitle("dMG-aligned baseline performance", fontsize=16, y=0.99)
    fig.tight_layout()
    return fig


def make_perturbation_figure() -> plt.Figure:
    scenarios = ["Flatten 20", "Amplify 20", "Amplify 50", "Stoch. strong"]
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 7.0), sharex=True)
    panels = [
        (axes[0], "MAE shift", "A. qsim MAE shift", "mm/day", (-0.06, 0.18), 0.01),
        (axes[1], "Event peak-error shift", "B. Basin-p99 event peak-error shift", "mm/day", (-3.4, 9.4), 0.18),
    ]
    width = 0.34
    x = np.arange(len(scenarios), dtype=np.float64)
    for ax, key, title, ylabel, ylim, offset in panels:
        for idx, label in enumerate(["dMG LSTM ensemble", "dHBV ensemble"]):
            bars = ax.bar(
                x + (idx - 0.5) * width,
                PERTURBATION_VALUES[label][key],
                width=width,
                label=label,
                color=COLORS[label],
                edgecolor="white",
                linewidth=0.8,
            )
            annotate_bars(ax, bars, offset)
        ax.axhline(0, color="#444444", linewidth=0.8)
        ax.set_title(title, fontsize=13, loc="left", pad=8)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_ylim(*ylim)
        style_axis(ax)
    axes[0].legend(frameon=False, ncol=2, fontsize=10, loc="upper left")
    axes[1].set_xticks(x, scenarios, fontsize=10)
    fig.suptitle("dMG-aligned perturbation sensitivity", fontsize=16, y=0.99)
    fig.tight_layout()
    return fig


def copy_to_overleaf(paths: list[Path], overleaf_fig_dir: Path) -> None:
    overleaf_fig_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        shutil.copy2(path, overleaf_fig_dir / path.name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-csv",
        type=Path,
        default=Path(
            "experiments/results/rating_curve_uncertainty/"
            "prediction_cache_dmg_aligned_epoch20/baseline_metrics_by_seed_and_ensemble.csv"
        ),
    )
    parser.add_argument(
        "--fig-dir",
        type=Path,
        default=Path("experiments/figures/rating_curve_uncertainty/multimodel_clean"),
    )
    parser.add_argument(
        "--overleaf-fig-dir",
        type=Path,
        default=Path("overleaf_rating_curve_uncertainty_multimodel_clean/figures"),
    )
    parser.add_argument("--skip-overleaf-copy", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    baseline_values = load_baseline_values(args.baseline_csv)
    generated: list[Path] = []
    generated.extend(save_figure(make_baseline_figure(baseline_values), args.fig_dir, "dmg_baseline_performance"))
    generated.extend(save_figure(make_perturbation_figure(), args.fig_dir, "dmg_perturbation_sensitivity"))
    if not args.skip_overleaf_copy:
        copy_to_overleaf(generated, args.overleaf_fig_dir)
    print("generated figures:")
    for path in generated:
        print(f"  {path}")
    if args.skip_overleaf_copy:
        print("overleaf copy: skipped")
    else:
        print(f"overleaf copy: {args.overleaf_fig_dir}")


if __name__ == "__main__":
    main()
