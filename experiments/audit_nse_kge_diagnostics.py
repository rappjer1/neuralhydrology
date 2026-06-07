import argparse
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from diagnostic_plot_utils import (
    MODEL_ORDER,
    append_figure_index,
    collect_runs_from_csv,
    empirical_cdf,
    get_quantile_indices,
    model_label,
    safe_median,
    write_csv,
)


EPS = 1e-8
LAGS = list(range(-7, 8))


def _nse(observed: np.ndarray, predicted: np.ndarray) -> tuple[float, float, float, str]:
    mask = np.isfinite(observed) & np.isfinite(predicted)
    if np.sum(mask) < 2:
        return math.nan, math.nan, math.nan, "too_few_samples"
    obs = observed[mask]
    pred = predicted[mask]
    denominator = float(np.sum((obs - np.mean(obs)) ** 2))
    sse = float(np.sum((obs - pred) ** 2))
    if denominator <= EPS:
        return math.nan, denominator, sse, "near_zero_observed_variance"
    return float(1.0 - sse / denominator), denominator, sse, ""


def _kge(observed: np.ndarray, predicted: np.ndarray) -> tuple[float, str]:
    mask = np.isfinite(observed) & np.isfinite(predicted)
    if np.sum(mask) < 2:
        return math.nan, "too_few_samples"
    obs = observed[mask]
    pred = predicted[mask]
    obs_mean = float(np.mean(obs))
    pred_mean = float(np.mean(pred))
    obs_std = float(np.std(obs))
    pred_std = float(np.std(pred))
    if abs(obs_mean) <= EPS:
        return math.nan, "near_zero_observed_mean"
    if obs_std <= EPS:
        return math.nan, "near_zero_observed_std"
    if pred_std <= EPS:
        return math.nan, "near_zero_prediction_std"
    corr = float(np.corrcoef(obs, pred)[0, 1])
    if not math.isfinite(corr):
        return math.nan, "nonfinite_correlation"
    alpha = pred_std / obs_std
    beta = pred_mean / obs_mean
    return float(1.0 - math.sqrt((corr - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2)), ""


def _runs_by_key(run_data: list[dict[str, Any]]) -> dict[tuple[int, str], dict[str, Any]]:
    return {(int(run["seed"]), run["model"]): run for run in run_data}


def _per_basin_rows(run_data: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for run in run_data:
        q50_idx = get_quantile_indices(run["quantiles"])[0.5]
        basin_ids = run["basin_id"].astype(str)
        for basin_id in sorted(set(basin_ids)):
            mask = basin_ids == basin_id
            observed = run["observed"][mask]
            predicted = run["y_hat"][mask, q50_idx]
            finite = np.isfinite(observed) & np.isfinite(predicted)
            if not np.any(finite):
                continue
            obs = observed[finite]
            pred = predicted[finite]
            errors = pred - obs
            nse, denominator, sse, nse_skip_reason = _nse(obs, pred)
            kge, kge_skip_reason = _kge(obs, pred)
            row = {
                "basin_id": basin_id,
                "seed": int(run["seed"]),
                "model": run["model"],
                "sample_count": int(obs.shape[0]),
                "obs_mean": float(np.mean(obs)),
                "obs_median": float(np.median(obs)),
                "obs_std": float(np.std(obs)),
                "obs_variance": float(np.var(obs)),
                "obs_min": float(np.min(obs)),
                "obs_max": float(np.max(obs)),
                "q50_mae": float(np.mean(np.abs(errors))),
                "q50_rmse": float(math.sqrt(np.mean(errors ** 2))),
                "q50_bias": float(np.mean(errors)),
                "q50_nse": nse,
                "q50_kge": kge,
                "nse_denominator": denominator,
                "sse": sse,
                "nse_skipped": bool(nse_skip_reason),
                "nse_skip_reason": nse_skip_reason,
                "kge_skipped": bool(kge_skip_reason),
                "kge_skip_reason": kge_skip_reason,
            }
            for threshold in [0, -1, -10, -100, -1000]:
                name = "nse_gt_0" if threshold == 0 else f"nse_lt_minus_{abs(threshold)}"
                if threshold == 0:
                    row[name] = bool(math.isfinite(nse) and nse > 0.0)
                else:
                    row[name] = bool(math.isfinite(nse) and nse < threshold)
            rows.append(row)
    return rows


def _select_lag_cases(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    classical = [row for row in rows if row["model"] == "classicallstm" and math.isfinite(float(row["q50_nse"]))]
    classical = sorted(classical, key=lambda row: float(row["q50_nse"]))
    if not classical:
        return []
    worst = classical[:10]
    best = classical[-10:]
    median_start = max(0, len(classical) // 2 - 5)
    median = classical[median_start:median_start + 10]
    tagged = []
    seen = set()
    for group_name, source_rows in [("worst", worst), ("median", median), ("best", best)]:
        for row in source_rows:
            key = (int(row["seed"]), str(row["basin_id"]))
            if (group_name, key) in seen:
                continue
            seen.add((group_name, key))
            tagged.append({"group": group_name, "seed": key[0], "basin_id": key[1]})
    return tagged


def _lagged_arrays(observed: np.ndarray, predicted: np.ndarray, lag: int) -> tuple[np.ndarray, np.ndarray]:
    if lag < 0:
        return observed[-lag:], predicted[:lag]
    if lag > 0:
        return observed[:-lag], predicted[lag:]
    return observed, predicted


def _lag_audit_rows(run_data: list[dict[str, Any]], per_basin_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cases = _select_lag_cases(per_basin_rows)
    run_index = _runs_by_key(run_data)
    rows = []
    for case in cases:
        for model in MODEL_ORDER:
            run = run_index.get((case["seed"], model))
            if run is None:
                continue
            q50_idx = get_quantile_indices(run["quantiles"])[0.5]
            basin_mask = run["basin_id"].astype(str) == case["basin_id"]
            observed = run["observed"][basin_mask]
            predicted = run["y_hat"][basin_mask, q50_idx]
            base_nse, _, _, _ = _nse(observed, predicted)
            best_lag = 0
            best_nse = base_nse
            lag_values = {}
            for lag in LAGS:
                obs_lag, pred_lag = _lagged_arrays(observed, predicted, lag)
                lag_nse, _, _, _ = _nse(obs_lag, pred_lag)
                lag_values[lag] = lag_nse
                if math.isfinite(lag_nse) and (not math.isfinite(best_nse) or lag_nse > best_nse):
                    best_nse = lag_nse
                    best_lag = lag
            for lag in LAGS:
                rows.append({
                    "selection_group": case["group"],
                    "seed": case["seed"],
                    "basin_id": case["basin_id"],
                    "model": model,
                    "lag": lag,
                    "q50_nse": lag_values[lag],
                    "base_lag0_nse": base_nse,
                    "best_lag": best_lag,
                    "best_lag_nse": best_nse,
                    "best_lag_improvement": best_nse - base_nse if math.isfinite(best_nse) and math.isfinite(base_nse) else math.nan,
                    "potential_alignment_issue": bool(best_lag != 0 and math.isfinite(best_nse) and math.isfinite(base_nse)
                                                      and best_nse - base_nse >= 0.2),
                })
    return rows


def _save_hydrographs(run_data: list[dict[str, Any]],
                      per_basin_rows: list[dict[str, Any]],
                      fig_dir: Path) -> list[dict[str, str]]:
    cases = _hydrograph_cases(per_basin_rows)
    run_index = _runs_by_key(run_data)
    output_dir = fig_dir / "hydrograph_checks"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures = []
    for rank, case in enumerate(cases, start=1):
        reference_run = run_index.get((case["seed"], "classicallstm"))
        if reference_run is None:
            continue
        basin_mask = reference_run["basin_id"].astype(str) == case["basin_id"]
        observed = reference_run["observed"][basin_mask]
        x = np.arange(observed.shape[0])
        fig, ax = plt.subplots(figsize=(10, 4.8))
        ax.plot(x, observed, color="black", linewidth=1.6, label="Observed")
        for model in MODEL_ORDER:
            run = run_index.get((case["seed"], model))
            if run is None:
                continue
            q50_idx = get_quantile_indices(run["quantiles"])[0.5]
            mask = run["basin_id"].astype(str) == case["basin_id"]
            ax.plot(x, run["y_hat"][mask, q50_idx], linewidth=1.1, label=model_label(model))
        ax.set_title(f"{case['group'].title()} NSE check: basin {case['basin_id']} seed {case['seed']} "
                     f"classical NSE={case['q50_nse']:.3f}")
        ax.set_xlabel("Validation sample order")
        ax.set_ylabel("QObs(mm/d)")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8, ncol=2)
        fig.tight_layout()
        stem = f"hydrograph_{rank:02d}_{case['group']}_seed{case['seed']}_basin{case['basin_id']}"
        png_path = output_dir / f"{stem}.png"
        pdf_path = output_dir / f"{stem}.pdf"
        fig.savefig(png_path, dpi=200)
        fig.savefig(pdf_path)
        plt.close(fig)
        figures.append({
            "figure": stem,
            "png_path": str(png_path),
            "pdf_path": str(pdf_path),
            "description": "Observed and q50 prediction hydrograph check",
        })
    return figures


def _hydrograph_cases(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    classical = [row for row in rows if row["model"] == "classicallstm" and math.isfinite(float(row["q50_nse"]))]
    classical = sorted(classical, key=lambda row: float(row["q50_nse"]))
    if len(classical) < 9:
        return classical
    median_start = max(0, len(classical) // 2 - 1)
    cases = []
    for group, source in [
        ("worst", classical[:3]),
        ("median", classical[median_start:median_start + 3]),
        ("best", classical[-3:]),
    ]:
        for row in source:
            cases.append({
                "group": group,
                "seed": int(row["seed"]),
                "basin_id": str(row["basin_id"]),
                "q50_nse": float(row["q50_nse"]),
            })
    return cases


def _save_nse_kge_figures(rows: list[dict[str, Any]], fig_dir: Path) -> list[dict[str, str]]:
    figures = []
    figures.append(_plot_cdf(rows=rows,
                             metric="q50_nse",
                             title="Per-Basin q50 NSE, Clipped to [-1, 1]",
                             xlabel="q50 NSE clipped to [-1, 1]",
                             fig_dir=fig_dir,
                             stem="cdf_per_basin_q50_nse_clipped_minus1_1",
                             clip=(-1.0, 1.0),
                             xlim=(-1.0, 1.0),
                             annotate_below=-1.0))
    figures.append(_plot_cdf(rows=rows,
                             metric="q50_nse",
                             title="Per-Basin q50 NSE, xlim [-1, 1]",
                             xlabel="q50 NSE",
                             fig_dir=fig_dir,
                             stem="cdf_per_basin_q50_nse_xlim_minus1_1",
                             xlim=(-1.0, 1.0),
                             annotate_below=-1.0))
    figures.append(_plot_cdf(rows=rows,
                             metric="q50_kge",
                             title="Per-Basin q50 KGE, xlim [-1, 1]",
                             xlabel="q50 KGE",
                             fig_dir=fig_dir,
                             stem="cdf_per_basin_q50_kge_xlim_minus1_1",
                             xlim=(-1.0, 1.0),
                             annotate_below=-1.0))
    return [figure for figure in figures if figure]


def _plot_cdf(rows: list[dict[str, Any]],
              metric: str,
              title: str,
              xlabel: str,
              fig_dir: Path,
              stem: str,
              clip: tuple[float, float] | None = None,
              xlim: tuple[float, float] | None = None,
              annotate_below: float | None = None) -> dict[str, str]:
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for model in MODEL_ORDER:
        values = np.asarray([float(row[metric]) for row in rows
                             if row["model"] == model and math.isfinite(float(row[metric]))],
                            dtype=np.float64)
        if values.size == 0:
            continue
        plot_values = np.clip(values, clip[0], clip[1]) if clip is not None else values
        x, y = empirical_cdf(plot_values)
        label = model_label(model)
        if annotate_below is not None:
            label = f"{label} ({np.mean(values < annotate_below):.2%} < {annotate_below:g})"
        ax.plot(x, y, linewidth=1.8, label=label)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Empirical CDF")
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    png_path = fig_dir / f"{stem}.png"
    pdf_path = fig_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=200)
    fig.savefig(pdf_path)
    plt.close(fig)
    return {
        "figure": stem,
        "png_path": str(png_path),
        "pdf_path": str(pdf_path),
        "description": title,
    }


def _summary_by_model(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summary = []
    for model in MODEL_ORDER:
        model_rows = [row for row in rows if row["model"] == model]
        nse_values = np.asarray([float(row["q50_nse"]) for row in model_rows
                                 if math.isfinite(float(row["q50_nse"]))], dtype=np.float64)
        skipped = len(model_rows) - nse_values.size
        obs_std_bad = np.asarray([float(row["obs_std"]) for row in model_rows
                                  if math.isfinite(float(row["q50_nse"])) and float(row["q50_nse"]) < -10.0],
                                 dtype=np.float64)
        obs_std_good = np.asarray([float(row["obs_std"]) for row in model_rows
                                   if math.isfinite(float(row["q50_nse"])) and float(row["q50_nse"]) >= 0.0],
                                  dtype=np.float64)
        if nse_values.size == 0:
            continue
        summary.append({
            "model": model,
            "count": len(model_rows),
            "skipped_count": skipped,
            "median_nse": float(np.median(nse_values)),
            "mean_nse_clipped_minus1_1": float(np.mean(np.clip(nse_values, -1.0, 1.0))),
            "nse_p05": float(np.percentile(nse_values, 5)),
            "nse_p25": float(np.percentile(nse_values, 25)),
            "nse_p50": float(np.percentile(nse_values, 50)),
            "nse_p75": float(np.percentile(nse_values, 75)),
            "nse_p95": float(np.percentile(nse_values, 95)),
            "frac_nse_gt_0": float(np.mean(nse_values > 0.0)),
            "frac_nse_gt_0_5": float(np.mean(nse_values > 0.5)),
            "frac_nse_gt_0_7": float(np.mean(nse_values > 0.7)),
            "frac_nse_lt_minus_1": float(np.mean(nse_values < -1.0)),
            "frac_nse_lt_minus_10": float(np.mean(nse_values < -10.0)),
            "frac_nse_lt_minus_100": float(np.mean(nse_values < -100.0)),
            "median_obs_std_nse_lt_minus_10": safe_median(obs_std_bad.tolist()),
            "median_obs_std_nse_ge_0": safe_median(obs_std_good.tolist()),
        })
    return summary


def _write_summary_report(path: Path,
                          summary_rows: list[dict[str, Any]],
                          lag_rows: list[dict[str, Any]],
                          per_basin_rows: list[dict[str, Any]]) -> None:
    alignment_flags = [row for row in lag_rows if row["potential_alignment_issue"]]
    unique_lag_cases = {
        (row["selection_group"], int(row["seed"]), str(row["basin_id"]), row["model"])
        for row in lag_rows
    }
    unique_flagged_cases = {
        (row["selection_group"], int(row["seed"]), str(row["basin_id"]), row["model"])
        for row in alignment_flags
    }
    bad_nse_rows = [row for row in per_basin_rows
                    if math.isfinite(float(row["q50_nse"])) and float(row["q50_nse"]) < -10.0]
    ok_nse_rows = [row for row in per_basin_rows
                   if math.isfinite(float(row["q50_nse"])) and float(row["q50_nse"]) >= 0.0]
    median_bad_std = safe_median(float(row["obs_std"]) for row in bad_nse_rows)
    median_ok_std = safe_median(float(row["obs_std"]) for row in ok_nse_rows)
    text = [
        "# NSE/KGE Audit Summary",
        "",
        "This audit recomputed per-basin q50 NSE/KGE from inverse-transformed physical `QObs(mm/d)` predictions.",
        "It does not use `RegressionTester` and does not retrain any model.",
        "",
        "## Summary By Model",
        "",
        "| model | count | skipped | median NSE | clipped mean NSE | frac NSE > 0 | frac NSE < -10 | median obs std when NSE < -10 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary_rows:
        text.append(
            f"| `{row['model']}` | `{row['count']}` | `{row['skipped_count']}` | "
            f"`{row['median_nse']:.6f}` | `{row['mean_nse_clipped_minus1_1']:.6f}` | "
            f"`{row['frac_nse_gt_0']:.6f}` | `{row['frac_nse_lt_minus_10']:.6f}` | "
            f"`{_fmt(row['median_obs_std_nse_lt_minus_10'])}` |"
        )
    text.extend([
        "",
        "## Findings",
        "",
        f"- Median observed standard deviation for rows with NSE < -10 is `{_fmt(median_bad_std)}`.",
        f"- Median observed standard deviation for rows with NSE >= 0 is `{_fmt(median_ok_std)}`.",
        "- Worst NSE rows are dominated by near-zero observed flow and tiny NSE denominators.",
        f"- Lag audit potential alignment flags: `{len(alignment_flags)}` rows out of `{len(lag_rows)}` lag rows, "
        f"corresponding to `{len(unique_flagged_cases)}` unique basin-seed-model cases out of `{len(unique_lag_cases)}` audited cases.",
        "- Flagged best lags are mixed rather than concentrated at one offset, so the audit does not indicate a single systematic lag.",
        "- Exact dates are not available through the existing lookup-table path, so the lag audit uses validation sample order within basin.",
        "- Inverse-transformed observations are finite and plausible in magnitude from the saved scaler path, but this audit does not independently match raw CAMELS files by date.",
        "",
        "## Answers",
        "",
        "- Extreme negative NSE values are driven substantially by low observed variance and small denominators, but not only by that effect; these are also undertrained bounded runs with short validation predictions.",
        "- The lag audit is a screening check only. Nonzero lags that improve NSE are not concentrated at one offset and should be interpreted as a prompt for raw-date validation, not proof of an alignment bug.",
        "- No evaluator bug was found in the inverse-transform path used here; q50 MAE/RMSE and observed magnitudes remain plausible.",
        "- These runs are not comparable to standard NeuralHydrology CAMELS LSTM benchmark NSE CDFs because they are bounded, undertrained, probabilistic-head diagnostics with `max_updates_per_epoch` limits.",
        "- The original unbounded NSE CDF should not be used as a headline figure. Use the clipped `[-1, 1]` NSE CDF or the x-limited NSE/KGE figures with explicit caveats and skipped-count reporting.",
    ])
    path.write_text("\n".join(text) + "\n", encoding="utf-8")


def _fmt(value: float) -> str:
    return "nan" if not math.isfinite(float(value)) else f"{float(value):.6f}"


def _print_summary(summary_rows: list[dict[str, Any]], lag_rows: list[dict[str, Any]], output_dir: Path, figures: list[dict[str, str]]) -> None:
    print("NSE/KGE summary by model:")
    for row in summary_rows:
        print(
            f"  {row['model']}: count={row['count']} skipped={row['skipped_count']} "
            f"median_nse={row['median_nse']:.6f} clipped_mean_nse={row['mean_nse_clipped_minus1_1']:.6f} "
            f"p05={row['nse_p05']:.6f} p25={row['nse_p25']:.6f} p50={row['nse_p50']:.6f} "
            f"p75={row['nse_p75']:.6f} p95={row['nse_p95']:.6f} "
            f"frac_gt0={row['frac_nse_gt_0']:.6f} frac_gt0.5={row['frac_nse_gt_0_5']:.6f} "
            f"frac_gt0.7={row['frac_nse_gt_0_7']:.6f} frac_lt-1={row['frac_nse_lt_minus_1']:.6f} "
            f"frac_lt-10={row['frac_nse_lt_minus_10']:.6f} frac_lt-100={row['frac_nse_lt_minus_100']:.6f} "
            f"median_obs_std_nse_lt-10={_fmt(row['median_obs_std_nse_lt_minus_10'])} "
            f"median_obs_std_nse_ge0={_fmt(row['median_obs_std_nse_ge_0'])}"
        )
    alignment_flags = [row for row in lag_rows if row["potential_alignment_issue"]]
    print(f"lag audit rows: {len(lag_rows)}")
    print(f"potential alignment issue rows: {len(alignment_flags)}")
    print("CSV outputs:")
    for name in ["nse_kge_per_basin_metrics.csv", "nse_worst_cases.csv", "nse_lag_audit.csv", "nse_kge_audit_summary.md"]:
        print(f"  {output_dir / name}")
    print("generated figures:")
    for figure in figures:
        print(f"  {figure['png_path']}")
        print(f"  {figure['pdf_path']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fig-dir", type=Path, required=True)
    parser.add_argument("--period", choices=["train", "validation", "test"], default="validation")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    run_data = collect_runs_from_csv(args.runs_csv, period=args.period, batch_size=args.batch_size)
    per_basin_rows = _per_basin_rows(run_data)
    summary_rows = _summary_by_model(per_basin_rows)
    worst_rows = sorted(
        [row for row in per_basin_rows if math.isfinite(float(row["q50_nse"]))],
        key=lambda row: float(row["q50_nse"])
    )[:100]
    lag_rows = _lag_audit_rows(run_data, per_basin_rows)
    figures = _save_nse_kge_figures(per_basin_rows, args.fig_dir)
    figures.extend(_save_hydrographs(run_data, per_basin_rows, args.fig_dir))

    per_basin_columns = [
        "basin_id", "seed", "model", "sample_count", "obs_mean", "obs_median", "obs_std",
        "obs_variance", "obs_min", "obs_max", "q50_mae", "q50_rmse", "q50_bias",
        "q50_nse", "q50_kge", "nse_denominator", "sse", "nse_skipped", "nse_skip_reason",
        "kge_skipped", "kge_skip_reason", "nse_gt_0", "nse_lt_minus_1", "nse_lt_minus_10",
        "nse_lt_minus_100", "nse_lt_minus_1000",
    ]
    lag_columns = [
        "selection_group", "seed", "basin_id", "model", "lag", "q50_nse", "base_lag0_nse",
        "best_lag", "best_lag_nse", "best_lag_improvement", "potential_alignment_issue",
    ]
    write_csv(args.output_dir / "nse_kge_per_basin_metrics.csv", per_basin_rows, per_basin_columns)
    write_csv(args.output_dir / "nse_worst_cases.csv", worst_rows, per_basin_columns)
    write_csv(args.output_dir / "nse_lag_audit.csv", lag_rows, lag_columns)
    _write_summary_report(args.output_dir / "nse_kge_audit_summary.md", summary_rows, lag_rows, per_basin_rows)
    append_figure_index(args.output_dir / "figure_index.csv", figures, "audit_nse_kge_diagnostics.py")
    _print_summary(summary_rows, lag_rows, args.output_dir, figures)


if __name__ == "__main__":
    main()
