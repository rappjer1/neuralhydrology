"""Regenerate readable Overleaf figures for the ensemble rating-curve manuscript."""

from __future__ import annotations

import csv
import math
import shutil
from dataclasses import dataclass
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm


ROOT = Path(__file__).resolve().parents[2]
RESULT_DIR = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "full_eval_ensemble"
OVERLEAF_FIG_DIR = ROOT / "overleaf_rating_curve_uncertainty_ensemble_clean" / "figures"
MIRROR_FIG_DIR = (
    ROOT / "experiments" / "figures" / "rating_curve_uncertainty" / "full_eval_ensemble" / "overleaf_clean"
)
STATIC_SANITY_DIR = ROOT / "experiments" / "figures" / "standard_lstm_static" / "test"
REGIONAL_FIG_DIR = ROOT / "experiments" / "figures" / "rating_curve_uncertainty" / "full_eval_ensemble" / "regional"

PERIOD = "test"
POINT_MODEL = "standard_cudalstm_ensemble"
QUANTILE_MODEL = "classicallstm_ensemble"

SCENARIOS = [
    "tail_flatten_20",
    "tail_amplify_20",
    "tail_amplify_50",
    "tail_stochastic_moderate",
    "tail_stochastic_strong",
]
SCENARIO_LABELS = {
    "tail_flatten_20": "Flatten 20%",
    "tail_amplify_20": "Amplify 20%",
    "tail_amplify_50": "Amplify 50%",
    "tail_stochastic_moderate": "Stoch. moderate",
    "tail_stochastic_strong": "Stoch. strong",
}
SCENARIO_COLORS = {
    "tail_flatten_20": "#2c7bb6",
    "tail_amplify_20": "#fdae61",
    "tail_amplify_50": "#d7191c",
    "tail_stochastic_moderate": "#1a9641",
    "tail_stochastic_strong": "#762a83",
}

METRIC_LABELS = {
    "q50_nse": "q50 NSE",
    "q50_mae": "q50 MAE",
    "mean_pinball": "Mean pinball",
    "q95_upper_miss_rate": "q95 upper miss rate",
    "event_pinball_q095_mean": "q95 event pinball",
    "q50_abs_error_at_peak_mean": "Peak q50 error",
}


@dataclass
class FigureRecord:
    filename: str
    source_data: str
    period: str
    model: str
    metric: str
    notes: str
    size_bytes: int


FIGURE_RECORDS: list[FigureRecord] = []


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.size": 12,
            "axes.titlesize": 17,
            "axes.labelsize": 14,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 11,
            "axes.grid": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def ensure_dirs() -> None:
    OVERLEAF_FIG_DIR.mkdir(parents=True, exist_ok=True)
    MIRROR_FIG_DIR.mkdir(parents=True, exist_ok=True)


def save_figure(
    fig: plt.Figure,
    stem: str,
    *,
    source_data: str,
    model: str,
    metric: str,
    notes: str,
) -> None:
    for out_dir in (OVERLEAF_FIG_DIR, MIRROR_FIG_DIR):
        for suffix in ("pdf", "png"):
            path = out_dir / f"{stem}.{suffix}"
            fig.savefig(path, dpi=320, bbox_inches="tight")
            if out_dir == OVERLEAF_FIG_DIR:
                FIGURE_RECORDS.append(
                    FigureRecord(
                        filename=path.name,
                        source_data=source_data,
                        period=PERIOD,
                        model=model,
                        metric=metric,
                        notes=notes,
                        size_bytes=path.stat().st_size,
                    )
                )
    plt.close(fig)


def copy_to_outputs(
    src: Path,
    stem: str,
    *,
    source_data: str,
    model: str,
    metric: str,
    notes: str,
) -> None:
    for out_dir in (OVERLEAF_FIG_DIR, MIRROR_FIG_DIR):
        dst = out_dir / f"{stem}{src.suffix.lower()}"
        shutil.copy2(src, dst)
        if out_dir == OVERLEAF_FIG_DIR:
            FIGURE_RECORDS.append(
                FigureRecord(
                    filename=dst.name,
                    source_data=source_data,
                    period=PERIOD,
                    model=model,
                    metric=metric,
                    notes=notes,
                    size_bytes=dst.stat().st_size,
                )
            )


def write_index() -> None:
    path = OVERLEAF_FIG_DIR / "figure_index.csv"
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=["filename", "source data", "period", "model", "metric", "notes", "size_bytes"],
        )
        writer.writeheader()
        for record in FIGURE_RECORDS:
            writer.writerow(
                {
                    "filename": record.filename,
                    "source data": record.source_data,
                    "period": record.period,
                    "model": record.model,
                    "metric": record.metric,
                    "notes": record.notes,
                    "size_bytes": record.size_bytes,
                }
            )
    mirror = MIRROR_FIG_DIR / "figure_index.csv"
    shutil.copy2(path, mirror)


def finite_array(values: pd.Series | np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return arr[np.isfinite(arr)]


def empirical_cdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.sort(finite_array(values))
    if len(values) == 0:
        return values, values
    probs = np.arange(1, len(values) + 1) / len(values)
    return values, probs


def add_clip_note(ax: plt.Axes, values: np.ndarray, xlim: tuple[float, float]) -> None:
    if len(values) == 0:
        return
    clipped = np.sum((values < xlim[0]) | (values > xlim[1]))
    if clipped:
        ax.text(
            0.02,
            0.05,
            f"Axis clipped; {clipped:,} points outside view",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=10,
            color="#444444",
        )


def padded_quantile_xlim(values: np.ndarray, low: float = 1, high: float = 99) -> tuple[float, float]:
    values = finite_array(values)
    if len(values) == 0:
        return (-1.0, 1.0)
    lo, hi = np.nanpercentile(values, [low, high])
    if math.isclose(lo, hi):
        margin = max(abs(lo) * 0.1, 0.01)
    else:
        margin = (hi - lo) * 0.08
    return float(lo - margin), float(hi + margin)


def plot_sanity_cdf() -> None:
    usecols = ["period", "scenario", "model", "q50_nse"]
    df = pd.read_csv(RESULT_DIR / "per_basin_metric_sensitivity.csv", usecols=usecols)
    subset = df[
        (df["period"] == PERIOD)
        & (df["scenario"] == "original")
        & (df["model"] == POINT_MODEL)
    ]

    if subset.empty:
        copy_to_outputs(
            STATIC_SANITY_DIR / "cdf_standard_lstm_nse.pdf",
            "standard_lstm_sanity_cdf",
            source_data="experiments/figures/standard_lstm_static/test/cdf_standard_lstm_nse.pdf",
            model=POINT_MODEL,
            metric="q50 NSE",
            notes="Fallback copied because standard ensemble rows were not found.",
        )
        copy_to_outputs(
            STATIC_SANITY_DIR / "cdf_standard_lstm_nse.png",
            "standard_lstm_sanity_cdf",
            source_data="experiments/figures/standard_lstm_static/test/cdf_standard_lstm_nse.png",
            model=POINT_MODEL,
            metric="q50 NSE",
            notes="Fallback copied because standard ensemble rows were not found.",
        )
        return

    values, probs = empirical_cdf(subset["q50_nse"])
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(values, probs, color="#1b4f72", lw=2.6)
    ax.set_xlim(-1, 1)
    ax.set_ylim(0, 1.01)
    ax.set_title("Test-period standard CudaLSTM ensemble NSE")
    ax.set_xlabel("q50 NSE")
    ax.set_ylabel("Fraction of basins")
    ax.grid(False)
    add_clip_note(ax, values, (-1, 1))
    save_figure(
        fig,
        "standard_lstm_sanity_cdf",
        source_data="per_basin_metric_sensitivity.csv",
        model=POINT_MODEL,
        metric="q50 NSE",
        notes="Empirical basin CDF; x-axis fixed to [-1, 1].",
    )


def plot_perturbation_behavior() -> None:
    hydro_cols = [
        "basin_id",
        "date",
        "period",
        "scenario",
        "realization",
        "original",
        "perturbed",
    ]
    hydro = pd.read_csv(RESULT_DIR / "hydrograph_examples.csv", usecols=hydro_cols, dtype={"basin_id": str})
    hydro = hydro[
        (hydro["period"] == PERIOD)
        & (hydro["scenario"] == "tail_amplify_50")
        & (hydro["realization"] == 0)
    ].copy()
    if hydro.empty:
        raise RuntimeError("No tail_amplify_50 hydrograph example rows found.")

    basin_id = hydro["basin_id"].iloc[0]
    hydro = hydro[hydro["basin_id"] == basin_id].copy()
    hydro["date"] = pd.to_datetime(hydro["date"])
    peak_date = hydro.loc[hydro["original"].idxmax(), "date"]
    start = peak_date - pd.Timedelta(days=50)
    end = peak_date + pd.Timedelta(days=50)
    window = hydro[(hydro["date"] >= start) & (hydro["date"] <= end)]

    audit_cols = [
        "period",
        "scenario",
        "realization",
        "p50_ratio",
        "p80_ratio",
        "p90_ratio",
        "p95_ratio",
        "p99_ratio",
    ]
    audit = pd.read_csv(RESULT_DIR / "perturbation_audit_full.csv", usecols=audit_cols)
    audit = audit[(audit["period"] == PERIOD) & (audit["scenario"].isin(SCENARIOS))]
    ratios = []
    for scenario in SCENARIOS:
        part = audit[audit["scenario"] == scenario]
        ratio_values = [
            part["p50_ratio"].median(),
            part["p80_ratio"].median(),
            part["p90_ratio"].median(),
            part["p95_ratio"].median(),
            part["p99_ratio"].median(),
        ]
        ratios.append((scenario, ratio_values))

    fig, axes = plt.subplots(2, 1, figsize=(8.3, 7.6), constrained_layout=True)
    axes[0].plot(window["date"], window["original"], label="Original target", color="#2c3e50", lw=2.4)
    axes[0].plot(
        window["date"],
        window["perturbed"],
        label="Amplify 50% target",
        color=SCENARIO_COLORS["tail_amplify_50"],
        lw=2.4,
    )
    axes[0].set_title("A. Example high-flow target perturbation")
    axes[0].set_ylabel("QObs (mm/d)")
    locator = mdates.AutoDateLocator(minticks=4, maxticks=6)
    axes[0].xaxis.set_major_locator(locator)
    axes[0].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    axes[0].tick_params(axis="x", labelrotation=0)
    axes[0].legend(frameon=False, loc="upper right")
    axes[0].grid(False)

    percentiles = np.array([50, 80, 90, 95, 99])
    for scenario, ratio_values in ratios:
        axes[1].plot(
            percentiles,
            ratio_values,
            marker="o",
            ms=5,
            lw=2.2,
            label=SCENARIO_LABELS[scenario],
            color=SCENARIO_COLORS[scenario],
        )
    axes[1].axhline(1.0, color="#555555", lw=1.2, ls="--")
    axes[1].set_title("B. Median target multiplier by flow percentile")
    axes[1].set_xlabel("Original-flow percentile")
    axes[1].set_ylabel("Perturbed / original target")
    axes[1].legend(frameon=False, ncol=2, loc="upper left")
    axes[1].grid(False)

    save_figure(
        fig,
        "perturbation_behavior",
        source_data="hydrograph_examples.csv; perturbation_audit_full.csv",
        model="target only",
        metric="target multiplier",
        notes="Two-row target behavior figure; no gridlines.",
    )


def plot_cdf_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    metric_col: str,
    *,
    title: str,
    xlabel: str,
    xlim: tuple[float, float] | None,
    quantile_xlim: tuple[float, float] | None = None,
) -> None:
    all_values = []
    for scenario in SCENARIOS:
        values = finite_array(df.loc[df["scenario"] == scenario, metric_col])
        if len(values) == 0:
            continue
        x, y = empirical_cdf(values)
        ax.plot(x, y, lw=2.2, label=SCENARIO_LABELS[scenario], color=SCENARIO_COLORS[scenario])
        all_values.append(values)

    combined = np.concatenate(all_values) if all_values else np.array([])
    if xlim is None:
        xlim = padded_quantile_xlim(combined, *(quantile_xlim or (1, 99)))
    ax.set_xlim(*xlim)
    ax.set_ylim(0, 1.01)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Fraction of basins/events")
    ax.legend(frameon=False, loc="best")
    ax.grid(False)
    add_clip_note(ax, combined, xlim)


def load_per_basin_deltas() -> pd.DataFrame:
    usecols = [
        "period",
        "scenario",
        "model",
        "q50_nse_delta_from_original",
        "mean_pinball_delta_from_original",
    ]
    df = pd.read_csv(RESULT_DIR / "per_basin_metric_sensitivity.csv", usecols=usecols)
    return df[(df["period"] == PERIOD) & (df["model"] == QUANTILE_MODEL) & (df["scenario"].isin(SCENARIOS))]


def plot_aggregate_metric_sensitivity() -> None:
    df = load_per_basin_deltas()
    fig, axes = plt.subplots(2, 1, figsize=(8.3, 8.2), constrained_layout=True)
    plot_cdf_panel(
        axes[0],
        df,
        "q50_nse_delta_from_original",
        title="A. q50 NSE shift CDF",
        xlabel="Perturbed target metric - original target metric (unitless)",
        xlim=(-0.25, 0.10),
    )
    plot_cdf_panel(
        axes[1],
        df,
        "mean_pinball_delta_from_original",
        title="B. Mean pinball shift CDF",
        xlabel="Perturbed target metric - original target metric (QObs mm/d)",
        xlim=None,
        quantile_xlim=(1, 99),
    )
    save_figure(
        fig,
        "aggregate_metric_sensitivity",
        source_data="per_basin_metric_sensitivity.csv",
        model=QUANTILE_MODEL,
        metric="q50 NSE; mean pinball",
        notes="Two stacked CDF panels; q50 NSE x-axis fixed to [-0.25, 0.10].",
    )


def plot_event_metric_sensitivity() -> None:
    usecols = [
        "period",
        "scenario",
        "model",
        "q50_abs_error_at_peak_delta_from_original",
        "event_pinball_q095_delta_from_original",
    ]
    df = pd.read_csv(RESULT_DIR / "event_metric_sensitivity.csv", usecols=usecols)
    df = df[(df["period"] == PERIOD) & (df["model"] == QUANTILE_MODEL) & (df["scenario"].isin(SCENARIOS))]

    fig, axes = plt.subplots(2, 1, figsize=(8.3, 8.2), constrained_layout=True)
    plot_cdf_panel(
        axes[0],
        df,
        "q50_abs_error_at_peak_delta_from_original",
        title="A. Basin-p99 peak q50 absolute error shift",
        xlabel="Perturbed target metric - original target metric (mm/d)",
        xlim=None,
        quantile_xlim=(1, 99),
    )
    plot_cdf_panel(
        axes[1],
        df,
        "event_pinball_q095_delta_from_original",
        title="B. Basin-p99 q95 event pinball shift",
        xlabel="Perturbed target metric - original target metric (QObs mm/d)",
        xlim=None,
        quantile_xlim=(1, 99),
    )
    save_figure(
        fig,
        "event_metric_sensitivity",
        source_data="event_metric_sensitivity.csv",
        model=QUANTILE_MODEL,
        metric="peak q50 error; q95 event pinball",
        notes="Two stacked event CDF panels; axes use 1st-99th percentile windows.",
    )


def metric_shift_matrix() -> tuple[list[str], list[str], np.ndarray]:
    aggregate = pd.read_csv(RESULT_DIR / "metric_sensitivity_summary.csv")
    event = pd.read_csv(RESULT_DIR / "event_sensitivity_summary.csv")
    aggregate = aggregate[aggregate["period"] == PERIOD]
    event = event[event["period"] == PERIOD]

    rows = [
        ("q50 NSE", aggregate, "q50_nse"),
        ("q50 MAE", aggregate, "q50_mae"),
        ("Mean pinball", aggregate, "mean_pinball"),
        ("q95 upper miss rate", aggregate, "q95_upper_miss_rate"),
        ("q95 event pinball", event, "event_pinball_q095_mean"),
        ("Peak q50 error", event, "q50_abs_error_at_peak_mean"),
    ]
    values = np.zeros((len(rows), len(SCENARIOS)), dtype=float)
    for i, (_, source, metric) in enumerate(rows):
        for j, scenario in enumerate(SCENARIOS):
            match = source[(source["scenario"] == scenario) & (source["metric"] == metric)]
            if match.empty:
                raise RuntimeError(f"Missing metric summary for {scenario} / {metric}")
            values[i, j] = float(match["median_delta"].iloc[0])
    return [row[0] for row in rows], [SCENARIO_LABELS[s] for s in SCENARIOS], values


def format_delta(value: float) -> str:
    if abs(value) >= 10:
        return f"{value:.2f}"
    if abs(value) >= 1:
        return f"{value:.3f}"
    if abs(value) >= 0.01:
        return f"{value:.3f}"
    return f"{value:.4f}"


def draw_row_normalized_heatmap(
    ax: plt.Axes,
    values: np.ndarray,
    row_labels: list[str],
    col_labels: list[str],
) -> None:
    scale = np.nanmax(np.abs(values), axis=1)
    scale[scale == 0] = 1.0
    normalized = values / scale[:, None]
    im = ax.imshow(normalized, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(len(col_labels)), labels=col_labels, rotation=30, ha="right")
    ax.set_yticks(np.arange(len(row_labels)), labels=row_labels)
    ax.set_title("B. Median metric shifts by scenario")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            color = "white" if abs(normalized[i, j]) > 0.65 else "#222222"
            ax.text(j, i, format_delta(values[i, j]), ha="center", va="center", fontsize=11, color=color)
    ax.tick_params(length=0)
    ax.grid(False)
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Row-normalized delta", fontsize=12)
    cbar.ax.tick_params(labelsize=10)
    ax.text(
        0.0,
        -0.20,
        "Colors are row-normalized; annotations show raw metric deltas.",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=11,
        color="#333333",
    )


def plot_reliability_metric_shift_summary() -> None:
    reliability = pd.read_csv(RESULT_DIR / "reliability.csv")
    reliability = reliability[
        (reliability["period"] == PERIOD)
        & (reliability["model"] == QUANTILE_MODEL)
        & (reliability["scenario"].isin(["original", "tail_amplify_20", "tail_amplify_50"]))
    ]
    reliability = reliability[reliability["realization_id"].astype(str) == "0"]

    fig, axes = plt.subplots(2, 1, figsize=(8.8, 9.6), constrained_layout=True)
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color="#444444", lw=1.4, ls="--", label="1:1")
    for scenario in ["original", "tail_amplify_20", "tail_amplify_50"]:
        part = reliability[reliability["scenario"] == scenario].sort_values("quantile")
        label = "Original" if scenario == "original" else SCENARIO_LABELS[scenario]
        color = "#2c3e50" if scenario == "original" else SCENARIO_COLORS[scenario]
        ax.plot(part["quantile"], part["observed_fraction"], marker="o", lw=2.3, ms=5, label=label, color=color)
    ax.set_xlim(0.03, 0.97)
    ax.set_ylim(0.0, 1.0)
    ax.set_title("A. Reliability under original and amplified targets")
    ax.set_xlabel("Nominal quantile")
    ax.set_ylabel("Observed fraction below prediction")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(False)

    row_labels, col_labels, values = metric_shift_matrix()
    draw_row_normalized_heatmap(axes[1], values, row_labels, col_labels)

    save_figure(
        fig,
        "reliability_metric_shift_summary",
        source_data="reliability.csv; metric_sensitivity_summary.csv; event_sensitivity_summary.csv",
        model=QUANTILE_MODEL,
        metric="reliability; median metric deltas",
        notes="Two stacked panels; heatmap colors row-normalized and annotations raw.",
    )


def plot_map_from_existing_png() -> None:
    src = REGIONAL_FIG_DIR / "feng_style_huc2_regions_map.png"
    image = mpimg.imread(src)
    fig, ax = plt.subplots(figsize=(9.0, 6.0))
    ax.imshow(image)
    ax.axis("off")
    save_figure(
        fig,
        "feng_style_huc2_regions_map",
        source_data=str(src.relative_to(ROOT)),
        model="regional assignment",
        metric="basin region",
        notes="Re-exported from existing regional map PNG to avoid oversized PDF while preserving labels.",
    )


def regional_matrix(metric_col: str) -> tuple[list[str], list[str], np.ndarray]:
    df = pd.read_csv(RESULT_DIR / "regional_event_sensitivity_summary.csv")
    df = df[
        (df["period"] == PERIOD)
        & (df["model"] == QUANTILE_MODEL)
        & (df["scenario"].isin(SCENARIOS))
    ]
    regions = [f"Region {i}" for i in range(1, 8)]
    values = np.full((len(regions), len(SCENARIOS)), np.nan)
    for i, region in enumerate(regions):
        for j, scenario in enumerate(SCENARIOS):
            part = df[(df["region"] == region) & (df["scenario"] == scenario)]
            if scenario.startswith("tail_stochastic"):
                part = part[part["summary_type"] == "stochastic_aggregate"]
            else:
                part = part[part["summary_type"] == "realization"]
            if part.empty:
                raise RuntimeError(f"Missing regional summary for {region} / {scenario}")
            values[i, j] = float(part[metric_col].iloc[0])
    return regions, [SCENARIO_LABELS[s] for s in SCENARIOS], values


def draw_regional_heatmap(
    ax: plt.Axes,
    values: np.ndarray,
    row_labels: list[str],
    col_labels: list[str],
    title: str,
    colorbar_label: str,
) -> None:
    max_abs = float(np.nanmax(np.abs(values)))
    if max_abs == 0:
        max_abs = 1.0
    im = ax.imshow(
        values,
        cmap="RdBu_r",
        norm=TwoSlopeNorm(vmin=-max_abs, vcenter=0.0, vmax=max_abs),
        aspect="auto",
    )
    ax.set_xticks(np.arange(len(col_labels)), labels=col_labels, rotation=25, ha="right")
    ax.set_yticks(np.arange(len(row_labels)), labels=row_labels)
    ax.set_title(title)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            color = "white" if abs(values[i, j]) > 0.62 * max_abs else "#222222"
            ax.text(j, i, format_delta(values[i, j]), ha="center", va="center", fontsize=12, color=color)
    ax.tick_params(length=0)
    ax.grid(False)
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label(colorbar_label, fontsize=12)
    cbar.ax.tick_params(labelsize=10)


def plot_regional_heatmaps() -> None:
    regions, col_labels, q95 = regional_matrix("median_q95_event_pinball_shift")
    _, _, peak = regional_matrix("median_peak_q50_error_shift")

    fig, ax = plt.subplots(figsize=(10.0, 6.5), constrained_layout=True)
    draw_regional_heatmap(
        ax,
        q95,
        regions,
        col_labels,
        "Regional q95 event pinball shift",
        "Delta q95 event pinball (QObs mm/d)",
    )
    save_figure(
        fig,
        "regional_heatmap_q95_event_pinball_shift",
        source_data="regional_event_sensitivity_summary.csv",
        model=QUANTILE_MODEL,
        metric="q95 event pinball",
        notes="Standalone full-width regional heatmap; no gridlines.",
    )

    fig, ax = plt.subplots(figsize=(10.0, 6.5), constrained_layout=True)
    draw_regional_heatmap(
        ax,
        peak,
        regions,
        col_labels,
        "Regional peak q50 error shift",
        "Delta peak q50 error (mm/d)",
    )
    save_figure(
        fig,
        "regional_heatmap_peak_q50_error_shift",
        source_data="regional_event_sensitivity_summary.csv",
        model=QUANTILE_MODEL,
        metric="peak q50 error",
        notes="Standalone full-width regional heatmap; no gridlines.",
    )

    fig, axes = plt.subplots(2, 1, figsize=(10.0, 11.0), constrained_layout=True)
    draw_regional_heatmap(
        axes[0],
        q95,
        regions,
        col_labels,
        "A. Regional q95 event pinball shift",
        "Delta q95 event pinball (QObs mm/d)",
    )
    draw_regional_heatmap(
        axes[1],
        peak,
        regions,
        col_labels,
        "B. Regional peak q50 error shift",
        "Delta peak q50 error (mm/d)",
    )
    save_figure(
        fig,
        "regional_heatmaps_combined",
        source_data="regional_event_sensitivity_summary.csv",
        model=QUANTILE_MODEL,
        metric="q95 event pinball; peak q50 error",
        notes="Two vertically stacked full-width regional heatmaps; no gridlines.",
    )


def print_sizes() -> None:
    print("Generated Overleaf figures:")
    for path in sorted(OVERLEAF_FIG_DIR.glob("*")):
        if path.suffix.lower() not in {".pdf", ".png", ".csv"}:
            continue
        size_kb = path.stat().st_size / 1024
        print(f"  {path.name}: {size_kb:.1f} KB")


def main() -> None:
    setup_style()
    ensure_dirs()
    plot_sanity_cdf()
    plot_perturbation_behavior()
    plot_aggregate_metric_sensitivity()
    plot_event_metric_sensitivity()
    plot_reliability_metric_shift_summary()
    plot_map_from_existing_png()
    plot_regional_heatmaps()
    write_index()
    print_sizes()


if __name__ == "__main__":
    main()
