import csv
import math
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from audit_extreme_tail import _collect_run, _get_quantile_index, _read_run_dirs_from_csv, _safe_mean


MODEL_ORDER = [
    "classicallstm",
    "quantumlstm",
    "quantumlstm_frozen",
    "randomfeaturelstm",
    "randompairfeaturelstm",
]
MODEL_LABELS = {
    "classicallstm": "ClassicalLSTM",
    "quantumlstm": "QuantumLSTM",
    "quantumlstm_frozen": "Frozen QuantumLSTM",
    "randomfeaturelstm": "RandomFeatureLSTM",
    "randompairfeaturelstm": "RandomPairFeatureLSTM",
}
PAIR_COMPARISONS = [
    ("quantumlstm_frozen", "classicallstm"),
    ("quantumlstm_frozen", "randompairfeaturelstm"),
    ("randompairfeaturelstm", "classicallstm"),
    ("quantumlstm", "quantumlstm_frozen"),
]
QUANTILES = [0.05, 0.1, 0.5, 0.9, 0.95]
QUANTILE_COLUMNS = {
    0.05: "q005",
    0.1: "q010",
    0.5: "q050",
    0.9: "q090",
    0.95: "q095",
}


def model_label(model: str) -> str:
    return MODEL_LABELS.get(model, model)


def q_label(quantile: float) -> str:
    return QUANTILE_COLUMNS.get(quantile, f"q{int(round(quantile * 100)):03d}")


def collect_runs_from_csv(runs_csv: Path, period: str, batch_size: int) -> list[dict[str, Any]]:
    run_dirs = _read_run_dirs_from_csv(runs_csv)
    runs = []
    for run_dir in run_dirs:
        print(f"collecting validation outputs: {run_dir}")
        run = _collect_run(run_dir=run_dir, period=period, batch_size=batch_size)
        if run["model"] in MODEL_ORDER:
            runs.append(run)
    return runs


def finite_mask(run: dict[str, Any]) -> np.ndarray:
    return np.isfinite(run["observed"]) & np.all(np.isfinite(run["y_hat"]), axis=1)


def safe_median(values: Iterable[float]) -> float:
    array = np.asarray(list(values), dtype=np.float64)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return math.nan
    return float(np.median(finite))


def empirical_cdf(values: Iterable[float]) -> tuple[np.ndarray, np.ndarray]:
    array = np.asarray(list(values), dtype=np.float64)
    array = np.sort(array[np.isfinite(array)])
    if array.size == 0:
        return array, array
    y = np.arange(1, array.size + 1, dtype=np.float64) / array.size
    return array, y


def save_cdf_figure(rows: list[dict[str, Any]],
                    metric: str,
                    title: str,
                    xlabel: str,
                    fig_dir: Path,
                    figure_name: str,
                    group_key: str = "model",
                    models: list[str] | None = None) -> dict[str, str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    models = models or MODEL_ORDER
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    plotted = False
    for model in models:
        values = [float(row[metric]) for row in rows
                  if row.get(group_key) == model and _is_finite_number(row.get(metric))]
        if not values:
            continue
        x, y = empirical_cdf(values)
        ax.plot(x, y, label=model_label(model), linewidth=1.8)
        plotted = True
    if not plotted:
        plt.close(fig)
        return {}
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Empirical CDF")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    png_path = fig_dir / f"{figure_name}.png"
    pdf_path = fig_dir / f"{figure_name}.pdf"
    fig.savefig(png_path, dpi=200)
    fig.savefig(pdf_path)
    plt.close(fig)
    return {"figure": figure_name, "png_path": str(png_path), "pdf_path": str(pdf_path)}


def save_paired_cdf_figure(rows: list[dict[str, Any]],
                           metric: str,
                           title: str,
                           xlabel: str,
                           fig_dir: Path,
                           figure_name: str) -> dict[str, str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    plotted = False
    for left_model, right_model in PAIR_COMPARISONS:
        values = [
            float(row["value_diff"]) for row in rows
            if row.get("metric") == metric
            and row.get("left_model") == left_model
            and row.get("right_model") == right_model
            and _is_finite_number(row.get("value_diff"))
        ]
        if not values:
            continue
        x, y = empirical_cdf(values)
        ax.plot(x, y, label=f"{model_label(left_model)} - {model_label(right_model)}", linewidth=1.8)
        plotted = True
    if not plotted:
        plt.close(fig)
        return {}
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Empirical CDF")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    png_path = fig_dir / f"{figure_name}.png"
    pdf_path = fig_dir / f"{figure_name}.pdf"
    fig.savefig(png_path, dpi=200)
    fig.savefig(pdf_path)
    plt.close(fig)
    return {"figure": figure_name, "png_path": str(png_path), "pdf_path": str(pdf_path)}


def save_reliability_figure(summary_rows: list[dict[str, Any]],
                            subset: str,
                            title: str,
                            fig_dir: Path,
                            figure_name: str) -> dict[str, str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    ax.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1.0, label="1:1")
    plotted = False
    for model in MODEL_ORDER:
        rows = [
            row for row in summary_rows
            if row["subset"] == subset and row["model"] == model and str(row["seed"]) == "all"
        ]
        if not rows:
            continue
        rows = sorted(rows, key=lambda row: float(row["quantile"]))
        ax.plot([float(row["quantile"]) for row in rows],
                [float(row["observed_fraction"]) for row in rows],
                marker="o",
                linewidth=1.8,
                label=model_label(model))
        plotted = True
    if not plotted:
        plt.close(fig)
        return {}
    ax.set_title(title)
    ax.set_xlabel("Nominal quantile")
    ax.set_ylabel("Observed fraction y <= predicted quantile")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    png_path = fig_dir / f"{figure_name}.png"
    pdf_path = fig_dir / f"{figure_name}.pdf"
    fig.savefig(png_path, dpi=200)
    fig.savefig(pdf_path)
    plt.close(fig)
    return {"figure": figure_name, "png_path": str(png_path), "pdf_path": str(pdf_path)}


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def append_figure_index(path: Path, rows: list[dict[str, str]], script_name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing_rows = []
    if path.exists():
        with path.open("r", newline="", encoding="utf-8") as fp:
            existing_rows.extend(row for row in csv.DictReader(fp) if row.get("script") != script_name)
    existing_rows.extend({"script": script_name, **row} for row in rows if row)
    columns = ["script", "figure", "png_path", "pdf_path", "description"]
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns)
        writer.writeheader()
        for row in existing_rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def _is_finite_number(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def get_quantile_indices(quantiles: list[float]) -> dict[float, int]:
    return {quantile: _get_quantile_index(quantiles, quantile) for quantile in QUANTILES}


def safe_mean(values: np.ndarray) -> float:
    return _safe_mean(values)
