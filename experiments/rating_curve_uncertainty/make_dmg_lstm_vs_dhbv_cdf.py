"""Build dMG-aligned dMG LSTM vs dHBV per-basin metric CDF figures."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "prediction_cache_dmg_aligned_epoch20"
RESULT_DIR = ROOT / "experiments" / "results" / "dmg_aligned_benchmark" / "figures_cdf"
FIGURE_DIR = ROOT / "experiments" / "figures" / "rating_curve_uncertainty" / "full_eval_dmg_aligned_epoch20"
TITLE = "High-Flow Target Uncertainty Alters Extreme-Event Streamflow Model Evaluation"

PERIOD = "dmg_simulation"
MODEL_FILES = {
    "dmg_lstm_ensemble": "dmg_simulation__dmg_lstm_ensemble__seedensemble.npz",
    "dhbv_ensemble": "dmg_simulation__dhbv_ensemble__seedensemble.npz",
}
MODEL_LABELS = {
    "dmg_lstm_ensemble": "dMG LSTM ensemble",
    "dhbv_ensemble": "dHBV ensemble",
}
MODEL_COLORS = {
    "dmg_lstm_ensemble": "#2c7bb6",
    "dhbv_ensemble": "#d7191c",
}


@dataclass(frozen=True)
class MetricSummary:
    model: str
    basin_count: int
    median_nse: float
    mean_nse_clipped: float
    fraction_nse_gt_0: float
    fraction_nse_gt_05: float
    fraction_nse_gt_07: float
    fraction_nse_lt_0: float
    basin_count_below_minus_one: int


def find_active_overleaf_dir() -> Path:
    candidates = sorted(ROOT.glob("overleaf*"))
    for candidate in candidates:
        main_tex = candidate / "main.tex"
        if not main_tex.exists():
            continue
        text = main_tex.read_text(encoding="utf-8", errors="ignore")
        if TITLE in text:
            return candidate
    raise RuntimeError(f"Could not find active Overleaf folder with title: {TITLE}")


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.size": 13,
            "axes.titlesize": 16,
            "axes.labelsize": 14,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
            "axes.grid": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_cache(model: str) -> dict[str, np.ndarray]:
    path = CACHE_DIR / MODEL_FILES[model]
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as data:
        required = [
            "basin_id",
            "date",
            "sample_index_within_basin",
            "observed_q_mm_d",
            "qsim_mm_d",
            "finite_observed",
            "finite_prediction",
        ]
        missing = [key for key in required if key not in data.files]
        if missing:
            raise RuntimeError(f"{path} is missing required fields: {missing}")
        return {key: data[key] for key in required}


def verify_alignment(reference: dict[str, np.ndarray], other: dict[str, np.ndarray]) -> dict[str, float | bool | int]:
    checks = {
        "basin_id_match": bool(np.array_equal(reference["basin_id"], other["basin_id"])),
        "date_match": bool(np.array_equal(reference["date"], other["date"])),
        "sample_index_match": bool(
            np.array_equal(reference["sample_index_within_basin"], other["sample_index_within_basin"])
        ),
        "finite_observed_match": bool(np.array_equal(reference["finite_observed"], other["finite_observed"])),
    }
    obs_diff = np.abs(reference["observed_q_mm_d"].astype(float) - other["observed_q_mm_d"].astype(float))
    finite_diff = obs_diff[np.isfinite(obs_diff)]
    max_obs_diff = float(np.max(finite_diff)) if finite_diff.size else 0.0
    checks["max_observed_abs_diff"] = max_obs_diff
    checks["sample_count"] = int(reference["basin_id"].shape[0])
    if not all(checks[key] for key in ["basin_id_match", "date_match", "sample_index_match"]):
        raise RuntimeError(f"Cache row alignment failed: {checks}")
    if max_obs_diff > 1e-8:
        raise RuntimeError(f"Observed target alignment failed: max abs diff {max_obs_diff:.12g} > 1e-8")
    return checks


def nse(obs: np.ndarray, pred: np.ndarray) -> float:
    denom = float(np.sum((obs - np.mean(obs)) ** 2))
    if denom <= 1e-12:
        return np.nan
    return float(1.0 - np.sum((obs - pred) ** 2) / denom)


def kge(obs: np.ndarray, pred: np.ndarray) -> float:
    obs_std = float(np.std(obs))
    pred_std = float(np.std(pred))
    obs_mean = float(np.mean(obs))
    pred_mean = float(np.mean(pred))
    if obs_std <= 1e-12 or pred_std <= 1e-12 or abs(obs_mean) <= 1e-12:
        return np.nan
    r = float(np.corrcoef(obs, pred)[0, 1])
    alpha = pred_std / obs_std
    beta = pred_mean / obs_mean
    return float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))


def compute_metrics(
    caches: dict[str, dict[str, np.ndarray]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    reference = caches["dmg_lstm_ensemble"]
    basin_ids = np.unique(reference["basin_id"])
    rows: list[dict[str, object]] = []
    skipped: list[dict[str, object]] = []

    for basin_id in basin_ids:
        basin_mask = reference["basin_id"] == basin_id
        obs = reference["observed_q_mm_d"][basin_mask].astype(float)
        finite_obs = reference["finite_observed"][basin_mask] & np.isfinite(obs)
        common_mask = finite_obs.copy()
        for model in MODEL_FILES:
            pred = caches[model]["qsim_mm_d"][basin_mask].astype(float)
            common_mask &= caches[model]["finite_prediction"][basin_mask] & np.isfinite(pred)

        n_samples = int(np.sum(common_mask))
        if n_samples < 2:
            skipped.append({"basin_id": basin_id, "reason": "fewer than 2 finite common samples", "n_samples": n_samples})
            continue
        obs_common = obs[common_mask]
        denom = float(np.sum((obs_common - np.mean(obs_common)) ** 2))
        if denom <= 1e-12:
            skipped.append({"basin_id": basin_id, "reason": "observed variance denominator near zero", "n_samples": n_samples})
            continue

        for model in MODEL_FILES:
            pred = caches[model]["qsim_mm_d"][basin_mask].astype(float)[common_mask]
            residual = pred - obs_common
            rows.append(
                {
                    "basin_id": basin_id,
                    "model": model,
                    "n_samples": n_samples,
                    "nse": nse(obs_common, pred),
                    "kge": kge(obs_common, pred),
                    "mae": float(np.mean(np.abs(residual))),
                    "rmse": float(np.sqrt(np.mean(residual**2))),
                    "bias": float(np.mean(residual)),
                }
            )

    metrics = pd.DataFrame(rows)
    skipped_df = pd.DataFrame(skipped, columns=["basin_id", "reason", "n_samples"])
    expected_count = len(basin_ids) - len(skipped_df)
    counts = metrics.groupby("model")["basin_id"].nunique().to_dict()
    if any(counts.get(model, 0) != expected_count for model in MODEL_FILES):
        raise RuntimeError(f"Metric basin counts are not aligned across models: {counts}, expected {expected_count}")
    return metrics, skipped_df


def summarize(metrics: pd.DataFrame) -> list[MetricSummary]:
    summaries: list[MetricSummary] = []
    for model in MODEL_FILES:
        values = metrics.loc[metrics["model"] == model, "nse"].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        summaries.append(
            MetricSummary(
                model=model,
                basin_count=int(values.size),
                median_nse=float(np.median(values)),
                mean_nse_clipped=float(np.mean(np.clip(values, -1.0, 1.0))),
                fraction_nse_gt_0=float(np.mean(values > 0.0)),
                fraction_nse_gt_05=float(np.mean(values > 0.5)),
                fraction_nse_gt_07=float(np.mean(values > 0.7)),
                fraction_nse_lt_0=float(np.mean(values < 0.0)),
                basin_count_below_minus_one=int(np.sum(values < -1.0)),
            )
        )
    return summaries


def empirical_cdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.sort(values[np.isfinite(values)])
    probs = np.arange(1, values.size + 1) / values.size
    return values, probs


def write_metric_csv(metrics: pd.DataFrame, skipped: pd.DataFrame) -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(RESULT_DIR / "dmg_lstm_vs_dhbv_per_basin_metrics.csv", index=False)
    skipped.to_csv(RESULT_DIR / "dmg_lstm_vs_dhbv_skipped_basins.csv", index=False)


def write_summary(
    summaries: list[MetricSummary],
    skipped: pd.DataFrame,
    alignment: dict[str, float | bool | int],
    overleaf_dir: Path,
) -> None:
    lines = [
        "# dMG LSTM vs dHBV NSE CDF summary",
        "",
        "## Alignment",
        "",
        f"- Basin IDs match: {alignment['basin_id_match']}",
        f"- Dates match: {alignment['date_match']}",
        f"- Sample indices match: {alignment['sample_index_match']}",
        f"- Finite observed masks match: {alignment['finite_observed_match']}",
        f"- Max observed target abs diff: {alignment['max_observed_abs_diff']:.12g}",
        f"- Sample count: {alignment['sample_count']:,}",
        "",
        "## Metrics",
        "",
        "| Model | Basins | Median NSE | Mean NSE clipped [-1,1] | NSE > 0 | NSE > 0.5 | NSE > 0.7 | NSE < 0 | NSE < -1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for summary in summaries:
        lines.append(
            "| "
            f"{summary.model} | "
            f"{summary.basin_count} | "
            f"{summary.median_nse:.6f} | "
            f"{summary.mean_nse_clipped:.6f} | "
            f"{summary.fraction_nse_gt_0:.6f} | "
            f"{summary.fraction_nse_gt_05:.6f} | "
            f"{summary.fraction_nse_gt_07:.6f} | "
            f"{summary.fraction_nse_lt_0:.6f} | "
            f"{summary.basin_count_below_minus_one} |"
        )
    lines.extend(
        [
            "",
            "## Skipped basins",
            "",
            f"- Skipped basin count: {len(skipped)}",
            "",
            "## Outputs",
            "",
            f"- Result directory: `{RESULT_DIR.relative_to(ROOT)}`",
            f"- Figure directory: `{FIGURE_DIR.relative_to(ROOT)}`",
            f"- Overleaf figure directory: `{(overleaf_dir / 'figures').relative_to(ROOT)}`",
        ]
    )
    (RESULT_DIR / "dmg_lstm_vs_dhbv_cdf_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_nse_cdf(metrics: pd.DataFrame, summaries: list[MetricSummary], overleaf_dir: Path) -> list[Path]:
    setup_style()
    fig, ax = plt.subplots(figsize=(7.8, 5.2))
    below_notes = []
    for model in MODEL_FILES:
        values = metrics.loc[metrics["model"] == model, "nse"].to_numpy(dtype=float)
        values, probs = empirical_cdf(values)
        ax.plot(values, probs, color=MODEL_COLORS[model], lw=2.6, label=MODEL_LABELS[model])
        below = int(np.sum(values < -1.0))
        if below:
            below_notes.append(f"{MODEL_LABELS[model]}: {below}")

    for threshold, label in [(0.0, "NSE = 0"), (0.5, "NSE = 0.5"), (0.7, "NSE = 0.7")]:
        ax.axvline(threshold, color="#555555", lw=1.1, ls="--")
        ax.text(threshold + 0.015, 0.97, label, rotation=90, va="top", ha="left", fontsize=10, color="#444444")

    if below_notes:
        ax.text(
            0.03,
            0.20,
            "Axis clipped at NSE = -1;\n" + "\n".join(below_notes) + " basins below -1",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=10,
            color="#333333",
        )

    ax.set_xlim(-1, 1)
    ax.set_ylim(0, 1.01)
    ax.set_title("dMG-aligned per-basin NSE CDF")
    ax.set_xlabel("NSE")
    ax.set_ylabel("Fraction of basins")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(False)

    output_dirs = [RESULT_DIR, FIGURE_DIR, overleaf_dir / "figures"]
    written: list[Path] = []
    for output_dir in output_dirs:
        output_dir.mkdir(parents=True, exist_ok=True)
        for suffix in ("pdf", "png"):
            path = output_dir / f"dmg_lstm_vs_dhbv_nse_cdf.{suffix}"
            fig.savefig(path, dpi=320, bbox_inches="tight")
            written.append(path)
    plt.close(fig)
    update_figure_index(overleaf_dir)
    return written


def update_figure_index(overleaf_dir: Path) -> None:
    index_path = overleaf_dir / "figures" / "figure_index.csv"
    if not index_path.exists():
        return
    with index_path.open("r", encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        rows = [row for row in reader if not row.get("filename", "").startswith("dmg_lstm_vs_dhbv_nse_cdf.")]
        fieldnames = reader.fieldnames or ["filename", "source data", "period", "model", "metric", "notes", "size_bytes"]
    for suffix in ("pdf", "png"):
        path = overleaf_dir / "figures" / f"dmg_lstm_vs_dhbv_nse_cdf.{suffix}"
        rows.append(
            {
                "filename": path.name,
                "source data": "prediction_cache_dmg_aligned_epoch20/*.npz",
                "period": PERIOD,
                "model": "dmg_lstm_ensemble; dhbv_ensemble",
                "metric": "per-basin NSE CDF",
                "notes": "Same-target dMG-aligned 20-epoch model-family comparison; no gridlines.",
                "size_bytes": str(path.stat().st_size),
            }
        )
    with index_path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    overleaf_dir = find_active_overleaf_dir()
    caches = {model: load_cache(model) for model in MODEL_FILES}
    alignment = verify_alignment(caches["dmg_lstm_ensemble"], caches["dhbv_ensemble"])
    metrics, skipped = compute_metrics(caches)
    summaries = summarize(metrics)
    write_metric_csv(metrics, skipped)
    write_summary(summaries, skipped, alignment, overleaf_dir)
    written = plot_nse_cdf(metrics, summaries, overleaf_dir)

    print("Alignment check:")
    for key, value in alignment.items():
        print(f"  {key}: {value}")
    print("Summary metrics:")
    for summary in summaries:
        print(
            "  "
            f"{summary.model}: basins={summary.basin_count}, "
            f"median_nse={summary.median_nse:.6f}, "
            f"mean_nse_clipped={summary.mean_nse_clipped:.6f}, "
            f"nse_gt_0={summary.fraction_nse_gt_0:.6f}, "
            f"nse_gt_0.5={summary.fraction_nse_gt_05:.6f}, "
            f"nse_gt_0.7={summary.fraction_nse_gt_07:.6f}, "
            f"nse_lt_0={summary.fraction_nse_lt_0:.6f}, "
            f"nse_below_minus_one={summary.basin_count_below_minus_one}"
        )
    print(f"Skipped basins: {len(skipped)}")
    print("Written figures:")
    for path in written:
        print(f"  {path}")


if __name__ == "__main__":
    main()
