"""Regenerate readable figures for the multimodel rating-curve manuscript."""

from __future__ import annotations

import csv
import math
import shutil
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm


ROOT = Path(__file__).resolve().parents[2]
NH_RESULT_DIR = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "full_eval_ensemble"
DMG_RESULT_DIR = (
    ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "full_eval_dmg_aligned_epoch20"
)
OVERLEAF_FIG_DIR = ROOT / "overleaf_rating_curve_uncertainty_multimodel_clean" / "figures"
MIRROR_FIG_DIR = ROOT / "experiments" / "figures" / "rating_curve_uncertainty" / "multimodel_clean"
REGIONAL_FIG_DIR = ROOT / "experiments" / "figures" / "rating_curve_uncertainty" / "full_eval_ensemble" / "regional"

NH_PERIOD = "test"
DMG_PERIOD = "dmg_simulation"
POINT_MODEL = "standard_cudalstm_ensemble"
QUANTILE_MODEL = "classicallstm_ensemble"
DMG_MODELS = ["dmg_lstm_ensemble", "dhbv_ensemble"]

SCENARIOS = [
    "tail_flatten_20",
    "tail_amplify_20",
    "tail_amplify_50",
    "tail_stochastic_moderate",
    "tail_stochastic_strong",
]
DMG_DISPLAY_SCENARIOS = [
    "tail_flatten_20",
    "tail_amplify_20",
    "tail_amplify_50",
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
MODEL_LABELS = {
    "dmg_lstm_ensemble": "dMG LSTM",
    "dhbv_ensemble": "dHBV",
}
MODEL_COLORS = {
    "dmg_lstm_ensemble": "#2c7bb6",
    "dhbv_ensemble": "#d7191c",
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
            "font.size": 13,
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
    period: str,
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
                        period=period,
                        model=model,
                        metric=metric,
                        notes=notes,
                        size_bytes=path.stat().st_size,
                    )
                )
    plt.close(fig)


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
    shutil.copy2(path, MIRROR_FIG_DIR / "figure_index.csv")


def finite_array(values: pd.Series | np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return arr[np.isfinite(arr)]


def empirical_cdf(values: pd.Series | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.sort(finite_array(values))
    if len(values) == 0:
        return values, values
    return values, np.arange(1, len(values) + 1) / len(values)


def padded_quantile_xlim(values: np.ndarray, low: float = 1, high: float = 99) -> tuple[float, float]:
    values = finite_array(values)
    if len(values) == 0:
        return (-1.0, 1.0)
    lo, hi = np.nanpercentile(values, [low, high])
    margin = max((hi - lo) * 0.08, 0.01) if not math.isclose(lo, hi) else max(abs(lo) * 0.1, 0.01)
    return float(lo - margin), float(hi + margin)


def fmt2(value: float, *, signed: bool = False) -> str:
    value = float(value)
    if abs(value) < 0.005:
        value = 0.0
    return f"{value:+.2f}" if signed else f"{value:.2f}"


def add_clip_note(ax: plt.Axes, values: np.ndarray, xlim: tuple[float, float]) -> None:
    values = finite_array(values)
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


def insert_nan_gaps(df: pd.DataFrame, date_col: str, value_cols: list[str]) -> pd.DataFrame:
    df = df.sort_values(date_col).reset_index(drop=True)
    rows: list[dict[str, object]] = []
    previous_date = None
    for row in df.to_dict("records"):
        current_date = row[date_col]
        if previous_date is not None and (current_date - previous_date).days > 1:
            gap_row = {col: np.nan for col in df.columns}
            gap_row[date_col] = previous_date + pd.Timedelta(days=1)
            for value_col in value_cols:
                gap_row[value_col] = np.nan
            rows.append(gap_row)
        rows.append(row)
        previous_date = current_date
    return pd.DataFrame(rows)


def plot_sanity_cdf() -> None:
    usecols = ["period", "scenario", "model", "q50_nse"]
    df = pd.read_csv(NH_RESULT_DIR / "per_basin_metric_sensitivity.csv", usecols=usecols)
    subset = df[
        (df["period"] == NH_PERIOD)
        & (df["scenario"] == "original")
        & (df["model"] == POINT_MODEL)
    ]
    values, probs = empirical_cdf(subset["q50_nse"])
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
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
        period=NH_PERIOD,
        model=POINT_MODEL,
        metric="q50 NSE",
        notes="Empirical basin CDF; x-axis fixed to [-1, 1]; no gridlines.",
    )


def plot_perturbation_behavior() -> None:
    hydro = pd.read_csv(
        NH_RESULT_DIR / "hydrograph_examples.csv",
        usecols=["basin_id", "date", "period", "scenario", "realization", "original", "perturbed"],
        dtype={"basin_id": str},
    )
    hydro = hydro[
        (hydro["period"] == NH_PERIOD)
        & (hydro["scenario"] == "tail_amplify_50")
        & (hydro["realization"] == 0)
    ].copy()
    if hydro.empty:
        raise RuntimeError("No NeuralHydrology tail_amplify_50 hydrograph rows found.")
    basin_id = hydro["basin_id"].iloc[0]
    hydro = hydro[hydro["basin_id"] == basin_id].copy()
    hydro["date"] = pd.to_datetime(hydro["date"])
    peak_date = hydro.loc[hydro["original"].idxmax(), "date"]
    window = hydro[(hydro["date"] >= peak_date - pd.Timedelta(days=35)) & (hydro["date"] <= peak_date + pd.Timedelta(days=35))]
    window = insert_nan_gaps(window, "date", ["original", "perturbed"])

    audit = pd.read_csv(
        NH_RESULT_DIR / "perturbation_audit_full.csv",
        usecols=["period", "scenario", "p50_ratio", "p80_ratio", "p90_ratio", "p95_ratio", "p99_ratio"],
    )
    audit = audit[(audit["period"] == NH_PERIOD) & (audit["scenario"].isin(SCENARIOS))]

    fig, axes = plt.subplots(2, 1, figsize=(8.4, 7.4), constrained_layout=True)
    axes[0].plot(window["date"], window["original"], label="Original target", color="#2c3e50", lw=2.4)
    axes[0].plot(
        window["date"],
        window["perturbed"],
        label="Amplify 50% target",
        color=SCENARIO_COLORS["tail_amplify_50"],
        lw=2.4,
    )
    axes[0].set_title("A. Event-centered target perturbation")
    axes[0].set_ylabel("QObs (mm/d)")
    locator = mdates.AutoDateLocator(minticks=4, maxticks=6)
    axes[0].xaxis.set_major_locator(locator)
    axes[0].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    axes[0].legend(frameon=False, loc="upper right")
    axes[0].grid(False)

    percentiles = np.array([50, 80, 90, 95, 99])
    for scenario in SCENARIOS:
        part = audit[audit["scenario"] == scenario]
        ratios = [
            part["p50_ratio"].median(),
            part["p80_ratio"].median(),
            part["p90_ratio"].median(),
            part["p95_ratio"].median(),
            part["p99_ratio"].median(),
        ]
        axes[1].plot(
            percentiles,
            ratios,
            marker="o",
            ms=5,
            lw=2.2,
            label=SCENARIO_LABELS[scenario],
            color=SCENARIO_COLORS[scenario],
        )
    axes[1].axhline(1.0, color="#555555", lw=1.1, ls="--")
    axes[1].set_title("B. Median target multiplier by percentile")
    axes[1].set_xlabel("Original-flow percentile")
    axes[1].set_ylabel("Perturbed / original target")
    axes[1].legend(frameon=False, ncol=2, loc="upper left")
    axes[1].grid(False)
    save_figure(
        fig,
        "perturbation_behavior",
        source_data="hydrograph_examples.csv; perturbation_audit_full.csv",
        period=NH_PERIOD,
        model="target only",
        metric="target multiplier",
        notes="Event-centered +/-35 day hydrograph; NaNs inserted across date gaps; no gridlines.",
    )


def plot_multiplier_line(result_dir: Path, stem: str, period: str, title: str) -> None:
    audit = pd.read_csv(
        result_dir / "perturbation_audit_full.csv",
        usecols=["period", "scenario", "p50_ratio", "p80_ratio", "p90_ratio", "p95_ratio", "p99_ratio"],
    )
    audit = audit[(audit["period"] == period) & (audit["scenario"].isin(SCENARIOS))]
    percentiles = np.array([50, 80, 90, 95, 99])
    fig, ax = plt.subplots(figsize=(8.0, 4.9))
    for scenario in SCENARIOS:
        part = audit[audit["scenario"] == scenario]
        ratios = np.array(
            [
                part["p50_ratio"].median(),
                part["p80_ratio"].median(),
                part["p90_ratio"].median(),
                part["p95_ratio"].median(),
                part["p99_ratio"].median(),
            ],
            dtype=float,
        )
        ax.plot(
            percentiles,
            ratios,
            marker="o",
            ms=5,
            lw=2.3,
            color=SCENARIO_COLORS[scenario],
            label=SCENARIO_LABELS[scenario],
        )
    ax.axhline(1.0, color="#555555", lw=1.1, ls="--")
    ax.set_title(title)
    ax.set_xlabel("Original-flow percentile")
    ax.set_ylabel("Median perturbed / original target")
    ax.legend(frameon=False, ncol=2, loc="upper left")
    ax.grid(False)
    save_figure(
        fig,
        stem,
        source_data="perturbation_audit_full.csv",
        period=period,
        model="target only",
        metric="target multiplier",
        notes="Compact median multiplier line plot; no gridlines.",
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
    ax.set_ylabel("Fraction")
    ax.legend(frameon=False, loc="best")
    ax.grid(False)
    add_clip_note(ax, combined, xlim)


def plot_aggregate_metric_sensitivity() -> None:
    df = pd.read_csv(
        NH_RESULT_DIR / "per_basin_metric_sensitivity.csv",
        usecols=["period", "scenario", "model", "q50_nse_delta_from_original", "mean_pinball_delta_from_original"],
    )
    df = df[(df["period"] == NH_PERIOD) & (df["model"] == QUANTILE_MODEL) & (df["scenario"].isin(SCENARIOS))]
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 8.1), constrained_layout=True)
    plot_cdf_panel(
        axes[0],
        df,
        "q50_nse_delta_from_original",
        title="A. q50 NSE shift CDF",
        xlabel="Perturbed target metric - original target metric",
        xlim=(-0.25, 0.10),
    )
    plot_cdf_panel(
        axes[1],
        df,
        "mean_pinball_delta_from_original",
        title="B. Mean pinball shift CDF",
        xlabel="Perturbed target metric - original target metric (mm/d)",
        xlim=None,
        quantile_xlim=(1, 99),
    )
    save_figure(
        fig,
        "aggregate_metric_sensitivity",
        source_data="per_basin_metric_sensitivity.csv",
        period=NH_PERIOD,
        model=QUANTILE_MODEL,
        metric="q50 NSE; mean pinball",
        notes="Two stacked CDF panels; no gridlines.",
    )


def plot_event_metric_sensitivity() -> None:
    df = pd.read_csv(
        NH_RESULT_DIR / "event_metric_sensitivity.csv",
        usecols=[
            "period",
            "scenario",
            "model",
            "q50_abs_error_at_peak_delta_from_original",
            "event_pinball_q095_delta_from_original",
        ],
    )
    df = df[(df["period"] == NH_PERIOD) & (df["model"] == QUANTILE_MODEL) & (df["scenario"].isin(SCENARIOS))]
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 8.1), constrained_layout=True)
    plot_cdf_panel(
        axes[0],
        df,
        "q50_abs_error_at_peak_delta_from_original",
        title="A. Basin-p99 peak q50 absolute-error shift",
        xlabel="Perturbed target metric - original target metric (mm/d)",
        xlim=None,
        quantile_xlim=(1, 99),
    )
    plot_cdf_panel(
        axes[1],
        df,
        "event_pinball_q095_delta_from_original",
        title="B. Basin-p99 q95 event pinball shift",
        xlabel="Perturbed target metric - original target metric (mm/d)",
        xlim=None,
        quantile_xlim=(1, 99),
    )
    save_figure(
        fig,
        "event_metric_sensitivity",
        source_data="event_metric_sensitivity.csv",
        period=NH_PERIOD,
        model=QUANTILE_MODEL,
        metric="peak q50 error; q95 event pinball",
        notes="Two stacked event CDF panels; no gridlines.",
    )


def metric_shift_matrix() -> tuple[list[str], list[str], np.ndarray]:
    aggregate = pd.read_csv(NH_RESULT_DIR / "metric_sensitivity_summary.csv")
    event = pd.read_csv(NH_RESULT_DIR / "event_sensitivity_summary.csv")
    aggregate = aggregate[aggregate["period"] == NH_PERIOD]
    event = event[event["period"] == NH_PERIOD]
    rows = [
        ("q50 NSE", aggregate, "q50_nse", 1.0),
        ("q50 MAE", aggregate, "q50_mae", 1.0),
        ("Mean pinball", aggregate, "mean_pinball", 1.0),
        ("q95 upper miss rate\n(pct. points)", aggregate, "q95_upper_miss_rate", 100.0),
        ("q95 event pinball", event, "event_pinball_q095_mean", 1.0),
        ("Peak q50 error", event, "q50_abs_error_at_peak_mean", 1.0),
    ]
    values = np.zeros((len(rows), len(SCENARIOS)), dtype=float)
    for i, (_, source, metric, scale) in enumerate(rows):
        for j, scenario in enumerate(SCENARIOS):
            match = source[(source["scenario"] == scenario) & (source["metric"] == metric)]
            if match.empty:
                raise RuntimeError(f"Missing metric summary for {scenario} / {metric}")
            values[i, j] = float(match["median_delta"].iloc[0]) * scale
    return [row[0] for row in rows], [SCENARIO_LABELS[s] for s in SCENARIOS], values


def draw_row_normalized_heatmap(ax: plt.Axes, values: np.ndarray, row_labels: list[str], col_labels: list[str]) -> None:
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
            ax.text(j, i, fmt2(values[i, j]), ha="center", va="center", fontsize=12, color=color)
    ax.tick_params(length=0)
    ax.grid(False)
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Row-normalized delta", fontsize=12)
    cbar.ax.tick_params(labelsize=10)
    ax.text(
        0.0,
        -0.20,
        "Colors are row-normalized; annotations show raw deltas.",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=11,
        color="#333333",
    )


def plot_reliability_metric_shift_summary() -> None:
    reliability = pd.read_csv(NH_RESULT_DIR / "reliability.csv")
    reliability = reliability[
        (reliability["period"] == NH_PERIOD)
        & (reliability["model"] == QUANTILE_MODEL)
        & (reliability["scenario"].isin(["original", "tail_amplify_20", "tail_amplify_50"]))
    ]
    reliability = reliability[reliability["realization_id"].astype(str) == "0"]
    fig, axes = plt.subplots(2, 1, figsize=(8.9, 9.7), constrained_layout=True)
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color="#444444", lw=1.3, ls="--", label="1:1")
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
    rows, cols, values = metric_shift_matrix()
    draw_row_normalized_heatmap(axes[1], values, rows, cols)
    save_figure(
        fig,
        "reliability_metric_shift_summary",
        source_data="reliability.csv; metric_sensitivity_summary.csv; event_sensitivity_summary.csv",
        period=NH_PERIOD,
        model=QUANTILE_MODEL,
        metric="reliability; median metric deltas",
        notes="Heatmap colors row-normalized; miss rate annotations in percentage points; no gridlines.",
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
        period=NH_PERIOD,
        model="regional assignment",
        metric="basin region",
        notes="Re-exported regional map; no axes or gridlines.",
    )


def regional_matrix(metric_col: str) -> tuple[list[str], list[str], np.ndarray]:
    df = pd.read_csv(NH_RESULT_DIR / "regional_event_sensitivity_summary.csv")
    df = df[
        (df["period"] == NH_PERIOD)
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
            ax.text(j, i, fmt2(values[i, j]), ha="center", va="center", fontsize=12, color=color)
    ax.tick_params(length=0)
    ax.grid(False)
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label(colorbar_label, fontsize=12)
    cbar.ax.tick_params(labelsize=10)


def plot_regional_heatmaps() -> None:
    regions, columns, q95 = regional_matrix("median_q95_event_pinball_shift")
    _, _, peak = regional_matrix("median_peak_q50_error_shift")
    fig, ax = plt.subplots(figsize=(10.0, 6.5), constrained_layout=True)
    draw_regional_heatmap(
        ax,
        q95,
        regions,
        columns,
        "Regional q95 event pinball shift",
        "Delta q95 event pinball (mm/d)",
    )
    save_figure(
        fig,
        "regional_heatmap_q95_event_pinball_shift",
        source_data="regional_event_sensitivity_summary.csv",
        period=NH_PERIOD,
        model=QUANTILE_MODEL,
        metric="q95 event pinball",
        notes="Standalone full-width regional heatmap; two-decimal annotations; no gridlines.",
    )
    fig, ax = plt.subplots(figsize=(10.0, 6.5), constrained_layout=True)
    draw_regional_heatmap(
        ax,
        peak,
        regions,
        columns,
        "Regional peak q50 error shift",
        "Delta peak q50 error (mm/d)",
    )
    save_figure(
        fig,
        "regional_heatmap_peak_q50_error_shift",
        source_data="regional_event_sensitivity_summary.csv",
        period=NH_PERIOD,
        model=QUANTILE_MODEL,
        metric="peak q50 error",
        notes="Standalone full-width regional heatmap; two-decimal annotations; no gridlines.",
    )
    fig, axes = plt.subplots(2, 1, figsize=(10.2, 11.0), constrained_layout=True)
    draw_regional_heatmap(
        axes[0],
        q95,
        regions,
        columns,
        "A. Regional q95 event pinball shift",
        "Delta q95 event pinball (mm/d)",
    )
    draw_regional_heatmap(
        axes[1],
        peak,
        regions,
        columns,
        "B. Regional peak q50 error shift",
        "Delta peak q50 error (mm/d)",
    )
    save_figure(
        fig,
        "regional_heatmaps_combined",
        source_data="regional_event_sensitivity_summary.csv",
        period=NH_PERIOD,
        model=QUANTILE_MODEL,
        metric="q95 event pinball; peak q50 error",
        notes="Two vertically stacked full-width regional heatmaps; two-decimal annotations; no gridlines.",
    )


def median_dmg_metric(metric_col: str, source_file: str) -> pd.DataFrame:
    df = pd.read_csv(DMG_RESULT_DIR / source_file)
    df = df[(df["period"] == DMG_PERIOD) & (df["model"].isin(DMG_MODELS))]
    df = df[df["scenario"].isin(DMG_DISPLAY_SCENARIOS)]
    rows = []
    for model in DMG_MODELS:
        for scenario in DMG_DISPLAY_SCENARIOS:
            part = df[(df["model"] == model) & (df["scenario"] == scenario)]
            if part.empty:
                raise RuntimeError(f"Missing dMG sensitivity rows for {model} / {scenario} / {metric_col}")
            rows.append(
                {
                    "model": model,
                    "scenario": scenario,
                    "median_delta": float(part[metric_col].median()),
                }
            )
    return pd.DataFrame(rows)


def draw_grouped_bars(ax: plt.Axes, data: pd.DataFrame, ylabel: str, title: str) -> None:
    x = np.arange(len(DMG_DISPLAY_SCENARIOS))
    width = 0.36
    values = np.asarray(data["median_delta"], dtype=float)
    max_abs = max(float(np.nanmax(np.abs(values))), 0.01)
    ymin = float(np.nanmin(values)) - 0.28 * max_abs
    ymax = float(np.nanmax(values)) + 0.34 * max_abs
    ax.set_ylim(ymin, ymax)
    offsets = {
        "dmg_lstm_ensemble": -width / 2,
        "dhbv_ensemble": width / 2,
    }
    for model in DMG_MODELS:
        part = data[data["model"] == model].set_index("scenario").loc[DMG_DISPLAY_SCENARIOS]
        bars = ax.bar(
            x + offsets[model],
            part["median_delta"],
            width=width,
            color=MODEL_COLORS[model],
            label=MODEL_LABELS[model],
        )
        for bar, value in zip(bars, part["median_delta"], strict=True):
            va = "bottom" if value >= 0 else "top"
            offset = 0.07 * max_abs
            y = value + offset if value >= 0 else value - offset
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y,
                fmt2(value),
                ha="center",
                va=va,
                fontsize=10,
                rotation=0,
            )
    ax.axhline(0, color="#444444", lw=1.1)
    ax.set_xticks(x, [SCENARIO_LABELS[s] for s in DMG_DISPLAY_SCENARIOS], rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    ax.grid(False)


def plot_dmg_perturbation_sensitivity() -> None:
    mae = median_dmg_metric("q50_mae_delta_from_original", "per_basin_metric_sensitivity.csv")
    peak = median_dmg_metric("q50_abs_error_at_peak_delta_from_original", "event_metric_sensitivity.csv")
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 8.4), constrained_layout=True)
    draw_grouped_bars(
        axes[0],
        mae,
        "Median qsim MAE shift (mm/d)",
        "A. dMG-aligned 20-epoch aggregate sensitivity",
    )
    draw_grouped_bars(
        axes[1],
        peak,
        "Median event peak-error shift (mm/d)",
        "B. dMG-aligned 20-epoch event sensitivity",
    )
    save_figure(
        fig,
        "dmg_perturbation_sensitivity",
        source_data="per_basin_metric_sensitivity.csv; event_metric_sensitivity.csv",
        period=DMG_PERIOD,
        model="dmg_lstm_ensemble; dhbv_ensemble",
        metric="qsim MAE shift; event peak-error shift",
        notes="Figure 10 replacement; grouped bars with two-decimal annotations; no gridlines.",
    )


def print_outputs() -> None:
    print("Regenerated figures:")
    for record in FIGURE_RECORDS:
        if record.filename.endswith(".pdf"):
            print(f"  {OVERLEAF_FIG_DIR / record.filename}")
            print(f"  {MIRROR_FIG_DIR / record.filename}")
    print("Gridlines: disabled in rcParams and explicitly disabled on all axes.")


def main() -> None:
    setup_style()
    ensure_dirs()
    plot_sanity_cdf()
    plot_perturbation_behavior()
    plot_multiplier_line(
        DMG_RESULT_DIR,
        "dmg_multiplier_percentile_line",
        DMG_PERIOD,
        "dMG-aligned median perturbation multiplier",
    )
    plot_aggregate_metric_sensitivity()
    plot_event_metric_sensitivity()
    plot_reliability_metric_shift_summary()
    plot_map_from_existing_png()
    plot_regional_heatmaps()
    plot_dmg_perturbation_sensitivity()
    write_index()
    print_outputs()


if __name__ == "__main__":
    main()
