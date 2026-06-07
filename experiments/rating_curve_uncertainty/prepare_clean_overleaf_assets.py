from __future__ import annotations

import argparse
import math
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm


DEFAULT_RESULTS_DIR = Path("experiments/results/rating_curve_uncertainty/full_eval_ensemble")
DEFAULT_FIGURE_DIR = Path("experiments/figures/rating_curve_uncertainty/full_eval_ensemble")
DEFAULT_OVERLEAF_DIR = Path("overleaf_rating_curve_uncertainty_clean")
SCENARIOS = [
    "tail_flatten_20",
    "tail_amplify_20",
    "tail_amplify_50",
    "tail_stochastic_moderate",
    "tail_stochastic_strong",
]


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _tex_escape(value: str) -> str:
    return value.replace("_", r"\_")


def _fmt(value: float, digits: int = 4) -> str:
    if not math.isfinite(float(value)):
        return ""
    return f"{float(value):.{digits}f}"


def _lookup(df: pd.DataFrame, period: str, scenario: str, metric: str) -> float:
    rows = df[
        df["period"].astype(str).eq(period)
        & df["scenario"].astype(str).eq(scenario)
        & df["metric"].astype(str).eq(metric)
    ]
    if rows.empty:
        return math.nan
    return float(rows.iloc[0]["median_delta"])


def _write_metric_table(results_dir: Path, overleaf_dir: Path) -> None:
    metric_summary = _read(results_dir / "metric_sensitivity_summary.csv")
    event_summary = _read(results_dir / "event_sensitivity_summary.csv")
    rows = [
        ("validation", "tail_flatten_20"),
        ("validation", "tail_amplify_20"),
        ("validation", "tail_amplify_50"),
        ("validation", "tail_stochastic_strong"),
        ("test", "tail_flatten_20"),
        ("test", "tail_amplify_20"),
        ("test", "tail_amplify_50"),
        ("test", "tail_stochastic_strong"),
    ]
    lines = [
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Period & Scenario & q50 NSE & q50 MAE & Mean pinball & q95 event pinball & Peak q50 error \\",
        r"\midrule",
    ]
    for period, scenario in rows:
        values = [
            _lookup(metric_summary, period, scenario, "q50_nse"),
            _lookup(metric_summary, period, scenario, "q50_mae"),
            _lookup(metric_summary, period, scenario, "mean_pinball"),
            _lookup(event_summary, period, scenario, "event_pinball_q095_mean"),
            _lookup(event_summary, period, scenario, "q50_abs_error_at_peak_mean"),
        ]
        lines.append(
            f"{_tex_escape(period)} & {_tex_escape(scenario)} & "
            + " & ".join(_fmt(value) for value in values)
            + r" \\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (overleaf_dir / "tables" / "metric_shift_summary.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_model_table(overleaf_dir: Path) -> None:
    lines = [
        r"\begin{tabular}{llll}",
        r"\toprule",
        r"Model & Type & Output & Purpose \\",
        r"\midrule",
        r"standard\_cudalstm\_ensemble & deterministic LSTM seed ensemble & mean q50-style point estimate & fixed prediction baseline \\",
        r"classicallstm\_ensemble & probabilistic LSTM seed ensemble & mean q0.05--q0.95 quantiles & quantile reference \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (overleaf_dir / "tables" / "model_summary.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _save(fig: plt.Figure, overleaf_path: Path, mirror_path: Path) -> None:
    overleaf_path.parent.mkdir(parents=True, exist_ok=True)
    mirror_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(overleaf_path)
    fig.savefig(overleaf_path.with_suffix(".png"), dpi=220)
    fig.savefig(mirror_path)
    fig.savefig(mirror_path.with_suffix(".png"), dpi=220)
    plt.close(fig)


def _plot_reliability(results_dir: Path, overleaf_dir: Path, mirror_dir: Path) -> None:
    reliability = _read(results_dir / "reliability.csv")
    df = reliability[
        reliability["period"].astype(str).eq("test")
        & reliability["model"].astype(str).eq("classicallstm_ensemble")
        & reliability["scenario"].astype(str).isin(["original", "tail_amplify_20", "tail_amplify_50"])
    ].copy()
    labels = {
        "original": "original",
        "tail_amplify_20": "amplify 20%",
        "tail_amplify_50": "amplify 50%",
    }
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    ax.plot([0, 1], [0, 1], color="0.2", linestyle="--", linewidth=1.0, label="ideal")
    for scenario, group in df.groupby("scenario", sort=False):
        grouped = group.groupby("quantile", as_index=False)["observed_fraction"].mean().sort_values("quantile")
        ax.plot(grouped["quantile"], grouped["observed_fraction"], marker="o", linewidth=1.8, label=labels[scenario])
    ax.set_xlabel("Nominal quantile")
    ax.set_ylabel("Observed fraction below prediction")
    ax.set_title("Test reliability")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend(frameon=False)
    _save(fig, overleaf_dir / "figures" / "reliability_under_perturbation.pdf",
          mirror_dir / "reliability_under_perturbation.pdf")


def _plot_heatmap(results_dir: Path, overleaf_dir: Path, mirror_dir: Path) -> None:
    metric_summary = _read(results_dir / "metric_sensitivity_summary.csv")
    event_summary = _read(results_dir / "event_sensitivity_summary.csv")
    row_specs = [
        ("q50 NSE", metric_summary, "q50_nse"),
        ("q50 MAE (mm/d)", metric_summary, "q50_mae"),
        ("mean pinball (mm/d)", metric_summary, "mean_pinball"),
        ("q95 upper miss rate", metric_summary, "q95_upper_miss_rate"),
        ("q95 event pinball (mm/d)", event_summary, "event_pinball_q095_mean"),
        ("peak q50 error (mm/d)", event_summary, "q50_abs_error_at_peak_mean"),
    ]
    raw = np.full((len(row_specs), len(SCENARIOS)), np.nan, dtype=float)
    for row_idx, (_, frame, metric) in enumerate(row_specs):
        for col_idx, scenario in enumerate(SCENARIOS):
            raw[row_idx, col_idx] = _lookup(frame, "test", scenario, metric)
    normalized = raw.copy()
    for row_idx in range(normalized.shape[0]):
        finite = np.abs(normalized[row_idx, np.isfinite(normalized[row_idx])])
        scale = float(np.max(finite)) if finite.size else 1.0
        if scale > 0:
            normalized[row_idx, :] = normalized[row_idx, :] / scale

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    image = ax.imshow(normalized, cmap="coolwarm", norm=TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0), aspect="auto")
    ax.set_xticks(np.arange(len(SCENARIOS)))
    ax.set_xticklabels([scenario.replace("tail_", "").replace("_", " ") for scenario in SCENARIOS], rotation=35, ha="right")
    ax.set_yticks(np.arange(len(row_specs)))
    ax.set_yticklabels([label for label, _, _ in row_specs])
    ax.set_title("Test-period median metric shifts")
    for row_idx in range(raw.shape[0]):
        for col_idx in range(raw.shape[1]):
            value = raw[row_idx, col_idx]
            if not math.isfinite(value):
                continue
            text_color = "white" if abs(normalized[row_idx, col_idx]) > 0.55 else "black"
            ax.text(col_idx, row_idx, _fmt(value, digits=3), ha="center", va="center", fontsize=8, color=text_color)
    cbar = fig.colorbar(image, ax=ax)
    cbar.set_label("Row-normalized delta")
    _save(fig, overleaf_dir / "figures" / "metric_shift_sensitivity_heatmap.pdf",
          mirror_dir / "metric_shift_sensitivity_heatmap.pdf")


def _copy_selected_figures(figure_dir: Path, overleaf_dir: Path, mirror_dir: Path) -> None:
    copies = {
        "hydrograph_examples/hydrograph_tail_amplify_20_01022500.pdf": "perturbation_hydrograph_example.pdf",
        "perturbation/scenario_multiplier_distribution_by_percentile.pdf": "perturbation_audit_multiplier_distribution.pdf",
        "metric_shift_cdfs/cdf_per_basin_shift_q50_nse.pdf": "aggregate_metric_shift_q50_nse.pdf",
        "metric_shift_cdfs/cdf_per_basin_shift_mean_pinball.pdf": "aggregate_metric_shift_mean_pinball.pdf",
        "event_cdfs/cdf_event_q50_abs_error_at_peak.pdf": "event_peak_q50_error_sensitivity.pdf",
        "event_cdfs/cdf_event_event_pinball_q095.pdf": "event_q95_pinball_sensitivity.pdf",
    }
    for source, dest_name in copies.items():
        source_path = figure_dir / source
        if not source_path.exists():
            raise FileNotFoundError(source_path)
        for dest_dir in (overleaf_dir / "figures", mirror_dir):
            dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, dest_dir / dest_name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURE_DIR)
    parser.add_argument("--overleaf-dir", type=Path, default=DEFAULT_OVERLEAF_DIR)
    parser.add_argument(
        "--mirror-dir",
        type=Path,
        default=DEFAULT_FIGURE_DIR / "clean_overleaf",
        help="Optional figure mirror for generated clean-paper assets.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _write_model_table(args.overleaf_dir)
    _write_metric_table(args.results_dir, args.overleaf_dir)
    _copy_selected_figures(args.figure_dir, args.overleaf_dir, args.mirror_dir)
    _plot_reliability(args.results_dir, args.overleaf_dir, args.mirror_dir)
    _plot_heatmap(args.results_dir, args.overleaf_dir, args.mirror_dir)
    print(f"updated clean Overleaf assets in {args.overleaf_dir}", flush=True)
    print(f"mirrored selected figures in {args.mirror_dir}", flush=True)


if __name__ == "__main__":
    main()
