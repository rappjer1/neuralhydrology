import argparse
import math
import pickle
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


EPS = 1e-8


def _find_results_file(run_dir: Path, period: str, epoch: int | None) -> Path:
    period_dir = run_dir / period
    if not period_dir.exists():
        raise FileNotFoundError(f"Missing period directory: {period_dir}")
    if epoch is not None:
        result_file = period_dir / f"model_epoch{epoch:03d}" / f"{period}_results.p"
        if not result_file.exists():
            raise FileNotFoundError(f"Missing result file: {result_file}")
        return result_file

    candidates = sorted(period_dir.glob(f"model_epoch*/{period}_results.p"))
    if not candidates:
        raise FileNotFoundError(f"No {period}_results.p files found under {period_dir}")

    def _epoch(path: Path) -> int:
        name = path.parent.name
        return int(name.replace("model_epoch", ""))

    return max(candidates, key=_epoch)


def _load_config(run_dir: Path) -> dict[str, Any]:
    with (run_dir / "config.yml").open("r", encoding="utf-8") as fp:
        return yaml.safe_load(fp)


def _result_arrays(basin_result: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    if "1D" not in basin_result or "xr" not in basin_result["1D"]:
        raise KeyError("Expected basin result to contain ['1D']['xr']")
    ds = basin_result["1D"]["xr"]
    obs_vars = [name for name in ds.data_vars if name.endswith("_obs")]
    sim_vars = [name for name in ds.data_vars if name.endswith("_sim")]
    if len(obs_vars) != 1 or len(sim_vars) != 1:
        raise ValueError(f"Expected one obs and one sim variable, got obs={obs_vars}, sim={sim_vars}")
    observed = np.asarray(ds[obs_vars[0]].values, dtype=np.float64).reshape(-1)
    predicted = np.asarray(ds[sim_vars[0]].values, dtype=np.float64).reshape(-1)
    return observed, predicted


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
    value = 1.0 - math.sqrt((corr - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2)
    return float(value), ""


def _compute_rows(results: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for basin_id, basin_result in sorted(results.items()):
        observed_all, predicted_all = _result_arrays(basin_result)
        valid = np.isfinite(observed_all) & np.isfinite(predicted_all)
        observed = observed_all[valid]
        predicted = predicted_all[valid]
        row: dict[str, Any] = {
            "basin_id": str(basin_id),
            "sample_count": int(observed.size),
            "skipped": False,
            "skip_reason": "",
        }
        if observed.size < 2:
            row.update({
                "skipped": True,
                "skip_reason": "too_few_finite_samples",
                "obs_mean": math.nan,
                "obs_median": math.nan,
                "obs_std": math.nan,
                "obs_variance": math.nan,
                "obs_min": math.nan,
                "obs_max": math.nan,
                "qsim_mae": math.nan,
                "qsim_rmse": math.nan,
                "qsim_bias": math.nan,
                "qsim_nse": math.nan,
                "qsim_kge": math.nan,
                "nse_denominator": math.nan,
                "sse": math.nan,
                "kge_skip_reason": "",
            })
            rows.append(row)
            continue

        errors = predicted - observed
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
        kge, kge_skip_reason = _kge(observed, predicted)
        row.update({
            "obs_mean": obs_mean,
            "obs_median": float(np.median(observed)),
            "obs_std": float(np.std(observed)),
            "obs_variance": float(np.var(observed)),
            "obs_min": float(np.min(observed)),
            "obs_max": float(np.max(observed)),
            "qsim_mae": float(np.mean(np.abs(errors))),
            "qsim_rmse": float(math.sqrt(np.mean(squared_errors))),
            "qsim_bias": float(np.mean(errors)),
            "qsim_nse": nse,
            "qsim_nse_skipped": bool(nse_skip_reason),
            "qsim_nse_skip_reason": nse_skip_reason,
            "qsim_kge": kge,
            "qsim_kge_skipped": bool(kge_skip_reason),
            "qsim_kge_skip_reason": kge_skip_reason,
            "nse_denominator": denominator,
            "sse": sse,
        })
        rows.append(row)
    return rows


def _finite(values: pd.Series) -> np.ndarray:
    array = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
    return array[np.isfinite(array)]


def _cdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    finite = np.sort(values[np.isfinite(values)])
    if finite.size == 0:
        return finite, finite
    y = np.arange(1, finite.size + 1, dtype=np.float64) / finite.size
    return finite, y


def _save_cdf(values: np.ndarray,
              title: str,
              xlabel: str,
              path_stem: Path,
              xlim: tuple[float, float] | None = None) -> list[Path]:
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    x, y = _cdf(values)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(x, y, linewidth=2.0, label="Standard CudaLSTM")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Empirical CDF")
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    png = path_stem.with_suffix(".png")
    pdf = path_stem.with_suffix(".pdf")
    fig.savefig(png, dpi=200)
    fig.savefig(pdf)
    plt.close(fig)
    return [png, pdf]


def _save_overlay(standard_rows: pd.DataFrame,
                  quantile_path: Path,
                  path_stem: Path,
                  period: str) -> list[Path]:
    if not quantile_path.exists():
        print(f"quantile diagnostics missing; skipping overlay: {quantile_path}")
        return []
    quantile = pd.read_csv(quantile_path)
    if "model" not in quantile.columns or "q50_nse" not in quantile.columns:
        print(f"quantile diagnostics missing model/q50_nse columns; skipping overlay: {quantile_path}")
        return []

    labels = {
        "classicallstm": "ClassicalLSTM quantile head",
        "quantumlstm": "QuantumLSTM",
        "quantumlstm_frozen": "Frozen QuantumLSTM",
        "randomfeaturelstm": "RandomFeatureLSTM",
        "randompairfeaturelstm": "RandomPairFeatureLSTM",
    }
    order = [
        "classicallstm",
        "quantumlstm",
        "quantumlstm_frozen",
        "randomfeaturelstm",
        "randompairfeaturelstm",
    ]
    fig, ax = plt.subplots(figsize=(7.4, 4.9))
    x, y = _cdf(_finite(standard_rows["qsim_nse"]))
    ax.plot(x, y, color="black", linewidth=2.2, label="Standard CudaLSTM")
    for model in order:
        subset = quantile[quantile["model"].eq(model)]
        values = _finite(subset["q50_nse"])
        if values.size == 0:
            continue
        x, y = _cdf(values)
        ax.plot(x, y, linewidth=1.4, alpha=0.8, label=labels.get(model, model))
    ax.set_title(f"{period.capitalize()} q50 NSE CDF: Standard LSTM vs bounded quantile diagnostics")
    ax.set_xlabel("NSE")
    ax.set_ylabel("Empirical CDF")
    ax.set_xlim(-1.0, 1.0)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    png = path_stem.with_suffix(".png")
    pdf = path_stem.with_suffix(".pdf")
    fig.savefig(png, dpi=200)
    fig.savefig(pdf)
    plt.close(fig)
    return [png, pdf]


def _summary(df: pd.DataFrame) -> dict[str, Any]:
    nse = _finite(df["qsim_nse"])
    kge = _finite(df["qsim_kge"])
    mae = _finite(df["qsim_mae"])
    summary: dict[str, Any] = {
        "basin_count": int(len(df)),
        "skipped_count": int(df["skipped"].sum()) if "skipped" in df else 0,
        "nse_valid_count": int(nse.size),
        "kge_valid_count": int(kge.size),
        "median_nse": float(np.median(nse)) if nse.size else math.nan,
        "mean_nse": float(np.mean(nse)) if nse.size else math.nan,
        "mean_nse_clipped_minus1_1": float(np.mean(np.clip(nse, -1.0, 1.0))) if nse.size else math.nan,
        "median_kge": float(np.median(kge)) if kge.size else math.nan,
        "median_mae": float(np.median(mae)) if mae.size else math.nan,
        "fraction_nse_gt_0": float(np.mean(nse > 0.0)) if nse.size else math.nan,
        "fraction_nse_gt_0_5": float(np.mean(nse > 0.5)) if nse.size else math.nan,
        "fraction_nse_gt_0_7": float(np.mean(nse > 0.7)) if nse.size else math.nan,
        "fraction_nse_lt_minus1": float(np.mean(nse < -1.0)) if nse.size else math.nan,
        "fraction_nse_lt_minus10": float(np.mean(nse < -10.0)) if nse.size else math.nan,
        "fraction_nse_lt_minus100": float(np.mean(nse < -100.0)) if nse.size else math.nan,
    }
    for percentile in [5, 25, 50, 75, 95]:
        summary[f"nse_p{percentile}"] = float(np.percentile(nse, percentile)) if nse.size else math.nan
        summary[f"kge_p{percentile}"] = float(np.percentile(kge, percentile)) if kge.size else math.nan
    return summary


def _write_summary(path: Path,
                   run_dir: Path,
                   period: str,
                   result_file: Path,
                   config: dict[str, Any],
                   summary: dict[str, Any],
                   generated_paths: list[Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Standard CudaLSTM CDF Diagnostic",
        "",
        f"- run_dir: `{run_dir}`",
        f"- period: `{period}`",
        f"- result_file: `{result_file}`",
        f"- model: `{config.get('model')}`",
        f"- head: `{config.get('head')}`",
        f"- loss: `{config.get('loss')}`",
        f"- hidden_size: `{config.get('hidden_size')}`",
        f"- seq_length: `{config.get('seq_length')}`",
        f"- batch_size: `{config.get('batch_size')}`",
        f"- epochs: `{config.get('epochs')}`",
        f"- max_updates_per_epoch: `{config.get('max_updates_per_epoch')}`",
        "",
        "## Summary",
        "",
    ]
    for key, value in summary.items():
        if isinstance(value, float):
            lines.append(f"- {key}: {value:.6f}")
        else:
            lines.append(f"- {key}: {value}")
    lines.extend(["", "## Generated Files", ""])
    for generated_path in generated_paths:
        lines.append(f"- `{generated_path}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--period", default="validation")
    parser.add_argument("--epoch", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/results/standard_lstm"))
    parser.add_argument("--fig-dir", type=Path, default=Path("experiments/figures/standard_lstm"))
    parser.add_argument("--quantile-diagnostics",
                        type=Path,
                        default=Path("experiments/results/cdf_diagnostics/nse_kge_per_basin_metrics.csv"))
    parser.add_argument("--no-overlay", action="store_true",
                        help="Skip the bounded-model overlay plot.")
    args = parser.parse_args()

    config = _load_config(args.run_dir)
    result_file = _find_results_file(args.run_dir, args.period, args.epoch)
    with result_file.open("rb") as fp:
        results = pickle.load(fp)

    rows = _compute_rows(results)
    df = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "standard_lstm_seed111_per_basin_metrics.csv"
    df.to_csv(csv_path, index=False)

    generated = [csv_path]
    generated.extend(_save_cdf(_finite(df["qsim_nse"]),
                               "Standard CudaLSTM validation NSE CDF",
                               "NSE",
                               args.fig_dir / "cdf_standard_lstm_nse",
                               xlim=(-1.0, 1.0)))
    generated.extend(_save_cdf(_finite(df["qsim_kge"]),
                               "Standard CudaLSTM validation KGE CDF",
                               "KGE",
                               args.fig_dir / "cdf_standard_lstm_kge",
                               xlim=(-1.0, 1.0)))
    generated.extend(_save_cdf(_finite(df["qsim_mae"]),
                               "Standard CudaLSTM validation MAE CDF",
                               "MAE [QObs(mm/d)]",
                               args.fig_dir / "cdf_standard_lstm_mae"))
    if args.period != "validation" and not args.no_overlay:
        print("Skipping bounded-model overlay for non-validation period; no matching bounded-model diagnostics were provided.")
    elif not args.no_overlay:
        generated.extend(_save_overlay(df,
                                       args.quantile_diagnostics,
                                       args.fig_dir / "cdf_nse_standard_vs_quantile_diagnostics",
                                       args.period))

    summary = _summary(df)
    summary_path = args.output_dir / "standard_lstm_seed111_cdf_summary.md"
    _write_summary(summary_path, args.run_dir, args.period, result_file, config, summary, generated)
    generated.append(summary_path)

    print(f"run_dir: {args.run_dir}")
    print(f"period: {args.period}")
    print(f"result_file: {result_file}")
    print(f"per_basin_csv: {csv_path}")
    print(f"summary_md: {summary_path}")
    print(f"basin_count: {summary['basin_count']}")
    print(f"skipped_count: {summary['skipped_count']}")
    print(f"nse_valid_count: {summary['nse_valid_count']}")
    print(f"median_nse: {summary['median_nse']:.6f}")
    print(f"mean_nse_clipped_minus1_1: {summary['mean_nse_clipped_minus1_1']:.6f}")
    print(f"nse_p05_p25_p50_p75_p95: {summary['nse_p5']:.6f}, {summary['nse_p25']:.6f}, "
          f"{summary['nse_p50']:.6f}, {summary['nse_p75']:.6f}, {summary['nse_p95']:.6f}")
    print(f"fraction_nse_gt_0: {summary['fraction_nse_gt_0']:.6f}")
    print(f"fraction_nse_gt_0_5: {summary['fraction_nse_gt_0_5']:.6f}")
    print(f"fraction_nse_gt_0_7: {summary['fraction_nse_gt_0_7']:.6f}")
    print(f"fraction_nse_lt_minus1: {summary['fraction_nse_lt_minus1']:.6f}")
    print(f"fraction_nse_lt_minus10: {summary['fraction_nse_lt_minus10']:.6f}")
    print(f"fraction_nse_lt_minus100: {summary['fraction_nse_lt_minus100']:.6f}")
    print(f"median_kge: {summary['median_kge']:.6f}")
    print(f"median_mae: {summary['median_mae']:.6f}")
    print("generated_figures:")
    for path in generated:
        if path.suffix.lower() in {".png", ".pdf"}:
            print(f"  {path}")


if __name__ == "__main__":
    main()
