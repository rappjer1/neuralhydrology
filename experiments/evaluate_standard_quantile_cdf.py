import argparse
import csv
import math
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit_extreme_tail import _collect_run, _get_quantile_index
from neuralhydrology.utils.config import Config


EPS = 1e-8
REQUIRED_QUANTILES = [0.05, 0.1, 0.5, 0.9, 0.95]


def _finite(values: Iterable[float]) -> np.ndarray:
    array = np.asarray(list(values), dtype=np.float64)
    return array[np.isfinite(array)]


def _safe_mean(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return math.nan
    return float(np.mean(finite))


def _safe_median(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return math.nan
    return float(np.median(finite))


def _kge(observed: np.ndarray, predicted: np.ndarray) -> tuple[float, str]:
    obs_mean = float(np.mean(observed))
    pred_mean = float(np.mean(predicted))
    obs_std = float(np.std(observed))
    pred_std = float(np.std(predicted))
    if observed.size < 2:
        return math.nan, "too_few_samples"
    if abs(obs_mean) <= EPS:
        return math.nan, "near_zero_observed_mean"
    if obs_std <= EPS:
        return math.nan, "near_zero_observed_std"
    if pred_std <= EPS:
        return math.nan, "near_zero_prediction_std"
    corr = float(np.corrcoef(observed, predicted)[0, 1])
    if not math.isfinite(corr):
        return math.nan, "nonfinite_correlation"
    alpha = pred_std / obs_std
    beta = pred_mean / obs_mean
    return float(1.0 - math.sqrt((corr - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2)), ""


def _quantile_name(quantile: float) -> str:
    return f"q{int(round(quantile * 100)):03d}"


def _empirical_cdf(values: Iterable[float]) -> tuple[np.ndarray, np.ndarray]:
    x = np.sort(_finite(values))
    if x.size == 0:
        return x, x
    y = np.arange(1, x.size + 1, dtype=np.float64) / x.size
    return x, y


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def _per_basin_rows(run: dict[str, Any]) -> list[dict[str, Any]]:
    quantiles = run["quantiles"]
    q05_idx = _get_quantile_index(quantiles, 0.05)
    q10_idx = _get_quantile_index(quantiles, 0.1)
    q50_idx = _get_quantile_index(quantiles, 0.5)
    q90_idx = _get_quantile_index(quantiles, 0.9)
    q95_idx = _get_quantile_index(quantiles, 0.95)

    valid_all = np.isfinite(run["observed"]) & np.all(np.isfinite(run["y_hat"]), axis=1)
    rows = []
    for basin_id in sorted({str(value) for value in run["basin_id"]}):
        mask = valid_all & (run["basin_id"].astype(str) == basin_id)
        observed = run["observed"][mask]
        y_hat = run["y_hat"][mask]
        row: dict[str, Any] = {
            "model": run["model"],
            "seed": run["seed"],
            "period": run["period"],
            "basin_id": basin_id,
            "sample_count": int(observed.shape[0]),
            "skipped": False,
            "skip_reason": "",
        }
        if observed.size < 2:
            row.update({"skipped": True, "skip_reason": "too_few_finite_samples"})
            rows.append(row)
            continue

        q50 = y_hat[:, q50_idx]
        errors = q50 - observed
        squared_errors = errors ** 2
        obs_mean = float(np.mean(observed))
        denominator = float(np.sum((observed - obs_mean) ** 2))
        sse = float(np.sum(squared_errors))
        if denominator <= EPS:
            nse = math.nan
            nse_skip_reason = "near_zero_observed_variance"
        else:
            nse = float(1.0 - sse / denominator)
            nse_skip_reason = ""
        kge, kge_skip_reason = _kge(observed, q50)
        pinball = run["pinball_by_quantile"][mask]
        crossing = y_hat[:, :-1] > y_hat[:, 1:]

        row.update({
            "obs_mean": obs_mean,
            "obs_median": float(np.median(observed)),
            "obs_std": float(np.std(observed)),
            "obs_variance": float(np.var(observed)),
            "obs_min": float(np.min(observed)),
            "obs_max": float(np.max(observed)),
            "q50_mae": float(np.mean(np.abs(errors))),
            "q50_rmse": float(math.sqrt(np.mean(squared_errors))),
            "q50_bias": float(np.mean(errors)),
            "q50_nse": nse,
            "q50_nse_skipped": bool(nse_skip_reason),
            "q50_nse_skip_reason": nse_skip_reason,
            "q50_kge": kge,
            "q50_kge_skipped": bool(kge_skip_reason),
            "q50_kge_skip_reason": kge_skip_reason,
            "mean_pinball": float(np.mean(pinball)),
            "q05_q95_coverage": float(np.mean(run["q05_q95_covered_sample"][mask])),
            "q10_q90_coverage": float(np.mean(run["q10_q90_covered_sample"][mask])),
            "q05_q95_coverage_error": abs(float(np.mean(run["q05_q95_covered_sample"][mask])) - 0.90),
            "q10_q90_coverage_error": abs(float(np.mean(run["q10_q90_covered_sample"][mask])) - 0.80),
            "q05_q95_width": float(np.mean(run["q05_q95_width_sample"][mask])),
            "q10_q90_width": float(np.mean(run["q10_q90_width_sample"][mask])),
            "crossing_rate": float(np.mean(crossing)) if crossing.size else math.nan,
            "nse_denominator": denominator,
            "sse": sse,
        })
        for idx, quantile in enumerate(quantiles):
            row[f"pinball_{_quantile_name(quantile)}"] = _safe_mean(pinball[:, idx])
        rows.append(row)
    return rows


def _overall_metrics(run: dict[str, Any]) -> dict[str, Any]:
    quantiles = run["quantiles"]
    valid = np.isfinite(run["observed"]) & np.all(np.isfinite(run["y_hat"]), axis=1)
    observed = run["observed"][valid]
    y_hat = run["y_hat"][valid]
    q05_idx = _get_quantile_index(quantiles, 0.05)
    q10_idx = _get_quantile_index(quantiles, 0.1)
    q50_idx = _get_quantile_index(quantiles, 0.5)
    q90_idx = _get_quantile_index(quantiles, 0.9)
    q95_idx = _get_quantile_index(quantiles, 0.95)
    q50 = y_hat[:, q50_idx]
    errors = q50 - observed
    pinball = run["pinball_by_quantile"][valid]

    rows = []
    reliability_rows = []
    for idx, quantile in enumerate(quantiles):
        reliability_rows.append({
            "model": run["model"],
            "seed": run["seed"],
            "period": run["period"],
            "quantile": quantile,
            "nominal_fraction": quantile,
            "observed_fraction": float(np.mean(observed <= y_hat[:, idx])) if observed.size else math.nan,
            "reliability_error": abs(float(np.mean(observed <= y_hat[:, idx])) - quantile) if observed.size else math.nan,
            "pinball": _safe_mean(pinball[:, idx]),
        })

    rows.append({
        "model": run["model"],
        "seed": run["seed"],
        "period": run["period"],
        "finite_sample_count": int(observed.size),
        "mean_pinball": _safe_mean(np.mean(pinball, axis=1)),
        "q50_mae": _safe_mean(np.abs(errors)),
        "q50_rmse": float(math.sqrt(np.mean(errors ** 2))) if observed.size else math.nan,
        "q50_bias": _safe_mean(errors),
        "q05_q95_coverage": float(np.mean((observed >= y_hat[:, q05_idx]) & (observed <= y_hat[:, q95_idx]))),
        "q10_q90_coverage": float(np.mean((observed >= y_hat[:, q10_idx]) & (observed <= y_hat[:, q90_idx]))),
        "q05_q95_coverage_error": abs(float(np.mean((observed >= y_hat[:, q05_idx]) & (observed <= y_hat[:, q95_idx]))) - 0.90),
        "q10_q90_coverage_error": abs(float(np.mean((observed >= y_hat[:, q10_idx]) & (observed <= y_hat[:, q90_idx]))) - 0.80),
        "q05_q95_width": _safe_mean(y_hat[:, q95_idx] - y_hat[:, q05_idx]),
        "q10_q90_width": _safe_mean(y_hat[:, q90_idx] - y_hat[:, q10_idx]),
        "crossing_rate": float(np.mean(y_hat[:, :-1] > y_hat[:, 1:])) if y_hat.size else math.nan,
    })
    for idx, quantile in enumerate(quantiles):
        rows[0][f"pinball_{_quantile_name(quantile)}"] = _safe_mean(pinball[:, idx])
    return {"summary_rows": rows, "reliability_rows": reliability_rows}


def _summary_from_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    df = pd.DataFrame(rows)
    nse = pd.to_numeric(df["q50_nse"], errors="coerce").to_numpy(dtype=np.float64)
    kge = pd.to_numeric(df["q50_kge"], errors="coerce").to_numpy(dtype=np.float64)
    mae = pd.to_numeric(df["q50_mae"], errors="coerce").to_numpy(dtype=np.float64)
    rmse = pd.to_numeric(df["q50_rmse"], errors="coerce").to_numpy(dtype=np.float64)
    mean_pinball = pd.to_numeric(df["mean_pinball"], errors="coerce").to_numpy(dtype=np.float64)
    return {
        "basin_count": int(len(df)),
        "skipped_count": int(df["skipped"].sum()) if "skipped" in df else 0,
        "q50_nse_valid_count": int(_finite(nse).size),
        "median_q50_nse": _safe_median(nse),
        "median_q50_kge": _safe_median(kge),
        "median_q50_mae": _safe_median(mae),
        "median_q50_rmse": _safe_median(rmse),
        "median_mean_pinball": _safe_median(mean_pinball),
        "fraction_q50_nse_gt_0": float(np.mean(_finite(nse) > 0.0)) if _finite(nse).size else math.nan,
        "fraction_q50_nse_gt_0_5": float(np.mean(_finite(nse) > 0.5)) if _finite(nse).size else math.nan,
        "fraction_q50_nse_gt_0_7": float(np.mean(_finite(nse) > 0.7)) if _finite(nse).size else math.nan,
    }


def _save_cdf(values: Iterable[float],
              title: str,
              xlabel: str,
              fig_dir: Path,
              figure_name: str,
              label: str) -> list[Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    x, y = _empirical_cdf(values)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(x, y, linewidth=2.0, label=label)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Empirical CDF")
    if "NSE" in xlabel or "KGE" in xlabel:
        ax.set_xlim(-1.0, 1.0)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    png = fig_dir / f"{figure_name}.png"
    pdf = fig_dir / f"{figure_name}.pdf"
    fig.savefig(png, dpi=200)
    fig.savefig(pdf)
    plt.close(fig)
    return [png, pdf]


def _save_overlay(quantile_rows: pd.DataFrame,
                  standard_rows_path: Path,
                  metric: str,
                  standard_metric: str,
                  title: str,
                  xlabel: str,
                  fig_dir: Path,
                  figure_name: str) -> list[Path]:
    if not standard_rows_path.exists():
        print(f"standard CudaLSTM per-basin CSV missing; skipping overlay: {standard_rows_path}")
        return []
    standard = pd.read_csv(standard_rows_path)
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    x, y = _empirical_cdf(standard[standard_metric])
    ax.plot(x, y, color="black", linewidth=2.2, label="Standard CudaLSTM")
    x, y = _empirical_cdf(quantile_rows[metric])
    ax.plot(x, y, linewidth=2.0, label="ClassicalLSTM quantile")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Empirical CDF")
    if "NSE" in xlabel or "KGE" in xlabel:
        ax.set_xlim(-1.0, 1.0)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    png = fig_dir / f"{figure_name}.png"
    pdf = fig_dir / f"{figure_name}.pdf"
    fig.savefig(png, dpi=200)
    fig.savefig(pdf)
    plt.close(fig)
    return [png, pdf]


def _columns(quantiles: list[float]) -> list[str]:
    return [
        "model", "seed", "period", "basin_id", "sample_count", "skipped", "skip_reason",
        "obs_mean", "obs_median", "obs_std", "obs_variance", "obs_min", "obs_max",
        "q50_mae", "q50_rmse", "q50_bias", "q50_nse", "q50_nse_skipped", "q50_nse_skip_reason",
        "q50_kge", "q50_kge_skipped", "q50_kge_skip_reason", "mean_pinball",
        "q05_q95_coverage", "q10_q90_coverage", "q05_q95_coverage_error", "q10_q90_coverage_error",
        "q05_q95_width", "q10_q90_width", "crossing_rate", "nse_denominator", "sse",
    ] + [f"pinball_{_quantile_name(q)}" for q in quantiles]


def _write_markdown(path: Path,
                    run: dict[str, Any],
                    cfg: Config,
                    summary: dict[str, Any],
                    overall: dict[str, Any],
                    reliability_rows: list[dict[str, Any]],
                    generated: list[Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Standard ClassicalLSTM Quantile CDF Diagnostic",
        "",
        f"- run_dir: `{run['run_dir']}`",
        f"- checkpoint: `{run['checkpoint']}`",
        f"- period: `{run['period']}`",
        f"- model: `{cfg.model}`",
        f"- loss: `{cfg.loss}`",
        f"- hidden_size: `{cfg.hidden_size}`",
        f"- seq_length: `{cfg.seq_length}`",
        f"- batch_size: `{cfg.batch_size}`",
        f"- epochs: `{cfg.epochs}`",
        f"- static_attributes_count: `{len(cfg.static_attributes)}`",
        f"- quantiles: `{cfg.quantiles}`",
        f"- monotonic_quantiles: `{cfg.monotonic_quantiles}`",
        "",
        "## Per-Basin Summary",
        "",
    ]
    for key, value in summary.items():
        lines.append(f"- {key}: {value:.6f}" if isinstance(value, float) else f"- {key}: {value}")
    lines.extend(["", "## Overall Physical-Space Summary", ""])
    for key, value in overall.items():
        if key in {"model", "seed", "period"}:
            continue
        lines.append(f"- {key}: {value:.6f}" if isinstance(value, float) else f"- {key}: {value}")
    lines.extend(["", "## Reliability", ""])
    for row in reliability_rows:
        lines.append(f"- q{row['quantile']:g}: observed_fraction={row['observed_fraction']:.6f}, "
                     f"error={row['reliability_error']:.6f}, pinball={row['pinball']:.6f}")
    lines.extend(["", "## Generated Files", ""])
    for generated_path in generated:
        lines.append(f"- `{generated_path}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--period", default="validation")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/results/standard_quantile"))
    parser.add_argument("--fig-dir", type=Path, default=Path("experiments/figures/standard_quantile"))
    parser.add_argument("--standard-cudalstm-csv", type=Path, default=None)
    parser.add_argument("--output-prefix", type=str, default=None)
    args = parser.parse_args()

    cfg = Config(args.run_dir / "config.yml")
    run = _collect_run(run_dir=args.run_dir, period=args.period, batch_size=args.batch_size)
    for quantile in REQUIRED_QUANTILES:
        _get_quantile_index(run["quantiles"], quantile)

    per_basin_rows = _per_basin_rows(run)
    summary = _summary_from_rows(per_basin_rows)
    overall = _overall_metrics(run)
    overall_row = overall["summary_rows"][0]
    reliability_rows = overall["reliability_rows"]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_prefix = args.output_prefix or cfg.experiment_name
    model_label = f"{cfg.experiment_name} quantile"
    per_basin_path = args.output_dir / f"{output_prefix}_per_basin_metrics.csv"
    summary_path = args.output_dir / f"{output_prefix}_summary.csv"
    reliability_path = args.output_dir / f"{output_prefix}_reliability.csv"
    _write_csv(per_basin_path, per_basin_rows, _columns(run["quantiles"]))
    _write_csv(summary_path, [overall_row], list(overall_row.keys()))
    _write_csv(reliability_path, reliability_rows, list(reliability_rows[0].keys()))

    per_basin_df = pd.DataFrame(per_basin_rows)
    generated = [per_basin_path, summary_path, reliability_path]
    generated.extend(_save_cdf(per_basin_df["q50_nse"],
                               f"{args.period.capitalize()} q50 NSE CDF: {cfg.experiment_name}",
                               "q50 NSE",
                               args.fig_dir,
                               f"cdf_{output_prefix}_q50_nse",
                               model_label))
    generated.extend(_save_cdf(per_basin_df["q50_kge"],
                               f"{args.period.capitalize()} q50 KGE CDF: {cfg.experiment_name}",
                               "q50 KGE",
                               args.fig_dir,
                               f"cdf_{output_prefix}_q50_kge",
                               model_label))
    generated.extend(_save_cdf(per_basin_df["q50_mae"],
                               f"{args.period.capitalize()} q50 MAE CDF: {cfg.experiment_name}",
                               "q50 MAE [QObs(mm/d)]",
                               args.fig_dir,
                               f"cdf_{output_prefix}_q50_mae",
                               model_label))

    if args.standard_cudalstm_csv is None:
        if args.period == "validation":
            standard_csv = Path("experiments/results/standard_lstm_static/standard_lstm_seed111_per_basin_metrics.csv")
        else:
            standard_csv = Path("experiments/results/standard_lstm_static") / args.period / "standard_lstm_seed111_per_basin_metrics.csv"
    else:
        standard_csv = args.standard_cudalstm_csv

    generated.extend(_save_overlay(per_basin_df, standard_csv, "q50_nse", "qsim_nse",
                                   f"{args.period.capitalize()} q50 NSE CDF: CudaLSTM vs {cfg.experiment_name}",
                                   "q50 NSE",
                                   args.fig_dir,
                                   f"cdf_standard_cudalstm_vs_{output_prefix}_q50_nse"))
    generated.extend(_save_overlay(per_basin_df, standard_csv, "q50_kge", "qsim_kge",
                                   f"{args.period.capitalize()} q50 KGE CDF: CudaLSTM vs {cfg.experiment_name}",
                                   "q50 KGE",
                                   args.fig_dir,
                                   f"cdf_standard_cudalstm_vs_{output_prefix}_q50_kge"))
    generated.extend(_save_overlay(per_basin_df, standard_csv, "q50_mae", "qsim_mae",
                                   f"{args.period.capitalize()} q50 MAE CDF: CudaLSTM vs {cfg.experiment_name}",
                                   "q50 MAE [QObs(mm/d)]",
                                   args.fig_dir,
                                   f"cdf_standard_cudalstm_vs_{output_prefix}_q50_mae"))

    markdown_path = args.output_dir / f"{output_prefix}_cdf_summary.md"
    _write_markdown(markdown_path, run, cfg, summary, overall_row, reliability_rows, generated)
    generated.append(markdown_path)

    print(f"run_dir: {run['run_dir']}")
    print(f"period: {run['period']}")
    print(f"checkpoint: {run['checkpoint']}")
    print(f"model: {cfg.model}")
    print(f"loss: {cfg.loss}")
    print(f"hidden_size: {cfg.hidden_size}")
    print(f"seq_length: {cfg.seq_length}")
    print(f"batch_size: {cfg.batch_size}")
    print(f"epochs: {cfg.epochs}")
    print(f"static_attributes_used: {len(cfg.static_attributes)}")
    print(f"quantiles: {cfg.quantiles}")
    print(f"monotonic_quantiles: {cfg.monotonic_quantiles}")
    print(f"per_basin_csv: {per_basin_path}")
    print(f"summary_csv: {summary_path}")
    print(f"reliability_csv: {reliability_path}")
    print(f"median_q50_nse: {summary['median_q50_nse']:.6f}")
    print(f"median_q50_kge: {summary['median_q50_kge']:.6f}")
    print(f"median_q50_mae: {summary['median_q50_mae']:.6f}")
    print(f"median_q50_rmse: {summary['median_q50_rmse']:.6f}")
    print(f"median_mean_pinball: {summary['median_mean_pinball']:.6f}")
    print(f"overall_mean_pinball: {overall_row['mean_pinball']:.6f}")
    print(f"overall_q05_q95_coverage: {overall_row['q05_q95_coverage']:.6f}")
    print(f"overall_q10_q90_coverage: {overall_row['q10_q90_coverage']:.6f}")
    print(f"overall_q05_q95_coverage_error: {overall_row['q05_q95_coverage_error']:.6f}")
    print(f"overall_q10_q90_coverage_error: {overall_row['q10_q90_coverage_error']:.6f}")
    print(f"overall_q05_q95_width: {overall_row['q05_q95_width']:.6f}")
    print(f"overall_q10_q90_width: {overall_row['q10_q90_width']:.6f}")
    print("reliability:")
    for row in reliability_rows:
        print(f"  q{row['quantile']:g}: observed_fraction={row['observed_fraction']:.6f}, "
              f"error={row['reliability_error']:.6f}, pinball={row['pinball']:.6f}")
    print("generated_figures:")
    for path in generated:
        if path.suffix.lower() in {".png", ".pdf"}:
            print(f"  {path}")


if __name__ == "__main__":
    main()
