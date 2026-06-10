from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_RESULTS_DIR = Path("experiments/results/rating_curve_uncertainty")
LOWER_IS_BETTER = {
    "q50_mae",
    "q50_rmse",
    "mean_pinball",
    "q05_q95_coverage_error",
    "q10_q90_coverage_error",
    "q95_upper_miss_rate",
    "q90_upper_miss_rate",
    "q50_abs_error_at_peak_mean",
    "event_pinball_q050_mean",
    "event_pinball_q090_mean",
    "event_pinball_q095_mean",
    "event_pinball_q005_mean",
    "event_pinball_q010_mean",
}
HIGHER_IS_BETTER = {
    "q50_nse",
    "q50_kge",
    "median_q50_nse",
    "median_q50_kge",
    "q05_q95_coverage",
    "q10_q90_coverage",
}
SUMMARY_METRICS = [
    "q50_nse",
    "q50_kge",
    "q50_mae",
    "q50_rmse",
    "q50_bias",
    "mean_pinball",
    "q05_q95_coverage",
    "q10_q90_coverage",
    "q05_q95_coverage_error",
    "q10_q90_coverage_error",
    "q95_upper_miss_rate",
    "q90_upper_miss_rate",
    "median_basin_p99_peak_q50_abs_error",
]
EVENT_METRICS = [
    "q50_abs_error_at_peak_mean",
    "event_pinball_q050_mean",
    "event_pinball_q090_mean",
    "event_pinball_q095_mean",
    "q05_q95_coverage_mean",
    "q95_upper_miss_mean",
    "q05_q95_width_at_peak_mean",
]


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _read_first_existing(paths: list[Path]) -> pd.DataFrame:
    for path in paths:
        if path.exists():
            return _read_csv(path)
    return pd.DataFrame()


def _finite_series(series: pd.Series) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
    return values[np.isfinite(values)]


def _safe_mean(series: pd.Series) -> float:
    values = _finite_series(series)
    return float(np.mean(values)) if values.size else math.nan


def _safe_median(series: pd.Series) -> float:
    values = _finite_series(series)
    return float(np.median(values)) if values.size else math.nan


def _write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _with_metric_deltas(df: pd.DataFrame, metrics: list[str], key_cols: list[str]) -> pd.DataFrame:
    if df.empty or "scenario" not in df or "original" not in set(df["scenario"]):
        return df
    available_metrics = [metric for metric in metrics if metric in df.columns]
    if not available_metrics:
        return df
    derived_columns = []
    for metric in available_metrics:
        derived_columns.extend([f"{metric}_original", f"{metric}_delta_from_original"])
    df = df.drop(columns=[column for column in derived_columns if column in df.columns])
    original = df[df["scenario"].eq("original")].copy()
    original = original[key_cols + available_metrics].rename(
        columns={metric: f"{metric}_original" for metric in available_metrics}
    )
    merged = df.merge(original, on=key_cols, how="left")
    for metric in available_metrics:
        current = pd.to_numeric(merged[metric], errors="coerce")
        base = pd.to_numeric(merged[f"{metric}_original"], errors="coerce")
        merged[f"{metric}_delta_from_original"] = current - base
    return merged


def _perturbation_audit(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    metrics = [
        "changed_fraction",
        "mean_abs_change",
        "p95_ratio",
        "p99_ratio",
        "max_ratio",
        "annual_max_ratio_mean",
        "p95_abs_change",
        "p99_abs_change",
        "max_abs_change",
        "annual_max_abs_change_mean",
    ]
    rows = []
    for key, group in df.groupby(["period", "scenario", "realization"], dropna=False):
        row: dict[str, Any] = dict(zip(["period", "scenario", "realization"], key))
        row["basin_count"] = int(group["basin_id"].nunique())
        for metric in metrics:
            if metric in group:
                row[f"{metric}_mean"] = _safe_mean(group[metric])
                row[f"{metric}_median"] = _safe_median(group[metric])
        rows.append(row)
    return pd.DataFrame(rows)


def _metric_shift_rows(df: pd.DataFrame, metrics: list[str], key_cols: list[str]) -> pd.DataFrame:
    if df.empty or "scenario" not in df or "original" not in set(df["scenario"]):
        return pd.DataFrame()
    available_metrics = [metric for metric in metrics if metric in df.columns]
    original = df[df["scenario"].eq("original")].copy()
    original = original[key_cols + available_metrics].rename(columns={metric: f"{metric}_original" for metric in available_metrics})
    rows = []
    perturbed = df[~df["scenario"].eq("original")].copy()
    merged = perturbed.merge(original, on=key_cols, how="left")
    for _, row in merged.iterrows():
        base = {column: row.get(column) for column in key_cols}
        base.update({
            "scenario": row.get("scenario"),
            "realization": row.get("realization"),
            "model": row.get("model"),
            "seed": row.get("seed"),
            "run_label": row.get("run_label"),
        })
        for metric in available_metrics:
            current = pd.to_numeric(pd.Series([row.get(metric)]), errors="coerce").iloc[0]
            original_value = pd.to_numeric(pd.Series([row.get(f"{metric}_original")]), errors="coerce").iloc[0]
            if not (math.isfinite(current) and math.isfinite(original_value)):
                continue
            rows.append({
                **base,
                "metric": metric,
                "original": float(original_value),
                "perturbed": float(current),
                "delta": float(current - original_value),
                "abs_delta": float(abs(current - original_value)),
            })
    return pd.DataFrame(rows)


def _shift_summary(shifts: pd.DataFrame) -> pd.DataFrame:
    if shifts.empty:
        return pd.DataFrame()
    rows = []
    for key, group in shifts.groupby(["period", "scenario", "metric"], dropna=False):
        row = dict(zip(["period", "scenario", "metric"], key))
        row["row_count"] = int(len(group))
        row["mean_delta"] = _safe_mean(group["delta"])
        row["median_delta"] = _safe_median(group["delta"])
        row["mean_abs_delta"] = _safe_mean(group["abs_delta"])
        row["max_abs_delta"] = float(np.max(_finite_series(group["abs_delta"]))) if _finite_series(group["abs_delta"]).size else math.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _ranking_rows(df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    if df.empty or "scenario" not in df or "original" not in set(df["scenario"]):
        return pd.DataFrame()
    rows = []
    available_metrics = [metric for metric in metrics if metric in df.columns]
    for period in sorted(df["period"].dropna().unique()):
        original_period = df[(df["period"].eq(period)) & (df["scenario"].eq("original"))]
        for metric in available_metrics:
            direction = "lower" if metric in LOWER_IS_BETTER else "higher" if metric in HIGHER_IS_BETTER else None
            if direction is None:
                continue
            base_values = original_period[["run_label", "model", "seed", metric]].copy()
            base_values[metric] = pd.to_numeric(base_values[metric], errors="coerce")
            base_values = base_values[np.isfinite(base_values[metric])]
            if base_values.empty:
                continue
            ascending = direction == "lower"
            base_values["original_rank"] = base_values[metric].rank(method="min", ascending=ascending)
            original_best = base_values.sort_values("original_rank").iloc[0]["run_label"]
            for (scenario, realization), group in df[
                (df["period"].eq(period)) & (~df["scenario"].eq("original"))
            ].groupby(["scenario", "realization"], dropna=False):
                scenario_values = group[["run_label", "model", "seed", metric]].copy()
                scenario_values[metric] = pd.to_numeric(scenario_values[metric], errors="coerce")
                scenario_values = scenario_values[np.isfinite(scenario_values[metric])]
                if scenario_values.empty:
                    continue
                scenario_values["perturbed_rank"] = scenario_values[metric].rank(method="min", ascending=ascending)
                perturbed_best = scenario_values.sort_values("perturbed_rank").iloc[0]["run_label"]
                merged = scenario_values.merge(base_values[["run_label", "original_rank"]], on="run_label", how="left")
                for _, row in merged.iterrows():
                    rows.append({
                        "period": period,
                        "scenario": scenario,
                        "realization": realization,
                        "metric": metric,
                        "direction": direction,
                        "run_label": row["run_label"],
                        "model": row["model"],
                        "seed": row["seed"],
                        "original_rank": row["original_rank"],
                        "perturbed_rank": row["perturbed_rank"],
                        "rank_delta": row["perturbed_rank"] - row["original_rank"],
                        "original_best": original_best,
                        "perturbed_best": perturbed_best,
                        "best_changed": bool(original_best != perturbed_best),
                    })
    return pd.DataFrame(rows)


def _ranking_summary(ranking_rows: pd.DataFrame) -> pd.DataFrame:
    if ranking_rows.empty:
        return pd.DataFrame()
    rows = []
    for key, group in ranking_rows.groupby(["period", "scenario", "realization", "metric"], dropna=False):
        row = dict(zip(["period", "scenario", "realization", "metric"], key))
        ordered = group.sort_values("perturbed_rank")
        row["original_best"] = ordered["original_best"].iloc[0]
        row["perturbed_best"] = ordered["perturbed_best"].iloc[0]
        row["best_changed"] = bool(ordered["best_changed"].astype(bool).any())
        row["ranking"] = ";".join(f"{r.run_label}:{r.perturbed_rank:g}" for r in ordered.itertuples())
        row["rank_changes"] = ";".join(f"{r.run_label}:{r.rank_delta:g}" for r in ordered.itertuples())
        rows.append(row)
    return pd.DataFrame(rows)


def _stochastic_realization_summary(metric_shifts: pd.DataFrame) -> pd.DataFrame:
    if metric_shifts.empty:
        return pd.DataFrame()
    stochastic = metric_shifts[metric_shifts["scenario"].astype(str).str.contains("stochastic", case=False, na=False)]
    if stochastic.empty:
        return pd.DataFrame()
    rows = []
    for key, group in stochastic.groupby(["period", "scenario", "realization", "metric"], dropna=False):
        values = pd.to_numeric(group["delta"], errors="coerce").to_numpy(dtype=np.float64)
        values = values[np.isfinite(values)]
        if values.size == 0:
            continue
        rows.append({
            "period": key[0],
            "scenario": key[1],
            "realization_id": key[2],
            "seed": "",
            "metric": key[3],
            "row_count": int(values.size),
            "mean_metric_shift": float(np.mean(values)),
            "metric_shift_q05": float(np.percentile(values, 5)),
            "metric_shift_q50": float(np.percentile(values, 50)),
            "metric_shift_q95": float(np.percentile(values, 95)),
        })
    return pd.DataFrame(rows)


def _write_markdown(
    path: Path,
    perturbation_audit: pd.DataFrame,
    metric_shift_summary: pd.DataFrame,
    event_shift_summary: pd.DataFrame,
    ranking_rows: pd.DataFrame,
) -> None:
    lines = ["# Rating-Curve Perturbation Sensitivity Audit", ""]
    if not perturbation_audit.empty:
        lines.append("## Perturbation Effects")
        for _, row in perturbation_audit.iterrows():
            lines.append(
                f"- {row['period']} {row['scenario']} r{row['realization']}: "
                f"median p99 ratio={row.get('p99_ratio_median', math.nan):.4f}, "
                f"median max ratio={row.get('max_ratio_median', math.nan):.4f}, "
                f"mean annual-max ratio={row.get('annual_max_ratio_mean_mean', math.nan):.4f}"
            )
        lines.append("")

    if not metric_shift_summary.empty:
        lines.append("## Metric Shifts")
        important = metric_shift_summary[
            metric_shift_summary["metric"].isin(["q50_nse", "q50_mae", "mean_pinball", "q95_upper_miss_rate"])
        ]
        for _, row in important.iterrows():
            lines.append(
                f"- {row['period']} {row['scenario']} {row['metric']}: "
                f"median delta={row['median_delta']:.6f}, mean abs delta={row['mean_abs_delta']:.6f}"
            )
        lines.append("")

    if not event_shift_summary.empty:
        lines.append("## Event Shifts")
        important = event_shift_summary[
            event_shift_summary["metric"].isin(["event_pinball_q095_mean", "q50_abs_error_at_peak_mean"])
        ]
        for _, row in important.iterrows():
            lines.append(
                f"- {row['period']} {row['scenario']} {row['metric']}: "
                f"median delta={row['median_delta']:.6f}, mean abs delta={row['mean_abs_delta']:.6f}"
            )
        lines.append("")

    if not ranking_rows.empty:
        changed = ranking_rows[ranking_rows["best_changed"].astype(bool)]
        total_checks = ranking_rows[["period", "scenario", "realization", "metric"]].drop_duplicates().shape[0]
        changed_checks = changed[["period", "scenario", "realization", "metric"]].drop_duplicates().shape[0]
        lines.extend([
            "## Ranking Robustness",
            f"- Best-model ranking changed in {changed_checks} of {total_checks} scenario-metric checks.",
            "",
        ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _metric_delta(metric_shift_summary: pd.DataFrame, metric: str) -> str:
    rows = metric_shift_summary[metric_shift_summary["metric"].eq(metric)] if not metric_shift_summary.empty else pd.DataFrame()
    if rows.empty:
        return "not available"
    parts = []
    for _, row in rows.iterrows():
        parts.append(f"{row['period']} {row['scenario']}: median delta {row['median_delta']:.6g}")
    return "; ".join(parts)


def _best_event_models(event_summary: pd.DataFrame) -> str:
    if event_summary.empty or "event_pinball_q095_mean" not in event_summary.columns:
        return "not available"
    rows = []
    for key, group in event_summary.groupby(["period", "scenario", "realization"], dropna=False):
        values = group.copy()
        values["event_pinball_q095_mean"] = pd.to_numeric(values["event_pinball_q095_mean"], errors="coerce")
        values = values[np.isfinite(values["event_pinball_q095_mean"])]
        if values.empty:
            continue
        best = values.sort_values("event_pinball_q095_mean").iloc[0]
        rows.append(f"{key[0]} {key[1]} r{key[2]}: {best['run_label']} ({best['event_pinball_q095_mean']:.6g})")
    return "; ".join(rows[:20]) if rows else "not available"


def _threshold_wording(results_dir: Path) -> str:
    metadata_paths = sorted((results_dir / "target_cache").glob("*.json"))
    threshold_sources: set[str] = set()
    threshold_periods: set[str] = set()
    for path in metadata_paths:
        try:
            with path.open("r", encoding="utf-8") as fp:
                metadata = json.load(fp)
        except (OSError, json.JSONDecodeError):
            continue
        source = str(metadata.get("threshold_source", "")).strip()
        period = str(metadata.get("threshold_period", "")).strip()
        if source:
            threshold_sources.add(source)
        if period:
            threshold_periods.add(period)

    if threshold_sources == {"cache_observed_period"}:
        period_label = "dMG simulation-period" if threshold_periods == {"dmg_simulation"} else "cached period"
        return (
            f"Thresholds and tail weights use basin-specific cached {period_label} QObs(mm/d) thresholds because "
            "these external dMG-aligned caches do not include NeuralHydrology config paths. Raw CAMELS files and "
            "synthetic data roots were not modified."
        )
    if threshold_sources and "cache_observed_period" in threshold_sources:
        sources = ", ".join(sorted(threshold_sources))
        return (
            f"Thresholds and tail weights use mixed threshold sources ({sources}); cached-period thresholds were "
            "used where NeuralHydrology config paths were unavailable. Raw CAMELS files and synthetic data roots "
            "were not modified."
        )
    return (
        "Thresholds and tail weights use basin-specific training-period QObs(mm/d) thresholds. Raw CAMELS files "
        "and synthetic data roots were not modified."
    )


def _write_observation_summary(
    path: Path,
    threshold_wording: str,
    metric_shift_summary: pd.DataFrame,
    event_shift_summary: pd.DataFrame,
    ranking_sensitivity: pd.DataFrame,
    stochastic_summary: pd.DataFrame,
    perturbation_audit: pd.DataFrame,
    event_summary: pd.DataFrame,
) -> None:
    ranking_flips = 0
    ranking_checks = 0
    if not ranking_sensitivity.empty and "best_changed" in ranking_sensitivity:
        changed = ranking_sensitivity["best_changed"].astype(str).str.lower().isin(["true", "1"])
        ranking_flips = int(changed.sum())
        ranking_checks = int(len(ranking_sensitivity))
    stochastic_note = "not run or no finite stochastic shifts found"
    if not stochastic_summary.empty:
        stochastic_note = (
            f"{len(stochastic_summary)} scenario/realization/metric summaries; "
            f"median mean shift {pd.to_numeric(stochastic_summary['mean_metric_shift'], errors='coerce').median():.6g}"
        )

    lines = [
        "# Observation Uncertainty Summary",
        "",
        threshold_wording,
        "",
        "## 1. Deterministic Metrics",
        f"- q50 NSE shifts: {_metric_delta(metric_shift_summary, 'q50_nse')}",
        f"- q50 MAE shifts: {_metric_delta(metric_shift_summary, 'q50_mae')}",
        f"- q50 KGE shifts: {_metric_delta(metric_shift_summary, 'q50_kge')}",
        "",
        "## 2. Probabilistic Metrics",
        f"- Mean pinball shifts: {_metric_delta(metric_shift_summary, 'mean_pinball')}",
        f"- q05-q95 coverage shifts: {_metric_delta(metric_shift_summary, 'q05_q95_coverage')}",
        f"- q95 upper-miss shifts: {_metric_delta(metric_shift_summary, 'q95_upper_miss_rate')}",
        "",
        "## 3. Event Sensitivity",
        f"- Event q95 pinball shifts: {_metric_delta(event_shift_summary, 'event_pinball_q095_mean')}",
        f"- Event q50 peak-error shifts: {_metric_delta(event_shift_summary, 'q50_abs_error_at_peak_mean')}",
        "Event metrics should be interpreted as more tail-sensitive than aggregate metrics when their shifts are larger in magnitude.",
        "",
        "## 4. Event Tail Model Summary",
        f"- Best q95 event-pinball models by scenario: {_best_event_models(event_summary)}",
        "If event-level metric magnitudes change under perturbed targets, the original event conclusion is "
        "observation-uncertainty sensitive even when the same clean-paper model remains best.",
        "",
        "## 5. Best-Model Identity Audit",
        f"- Best-model identity changed in {ranking_flips} of {ranking_checks} period/scenario/realization/metric checks.",
        "These identity checks are retained as an audit; the clean-paper interpretation emphasizes metric magnitudes "
        "and event-level sensitivity.",
        "",
        "## 6. Stochastic Perturbations",
        f"- Stochastic realization summary: {stochastic_note}",
        "",
        "## 7. Sensitivity Motivation",
        "Evaluation-only sensitivity is sufficient to motivate follow-up uncertainty-aware experiments when metric "
        "magnitudes or event conclusions change under plausible rating-curve perturbations.",
        "",
        "## Perturbation Audit",
    ]
    if perturbation_audit.empty:
        lines.append("- No perturbation audit rows available.")
    else:
        for _, row in perturbation_audit.iterrows():
            lines.append(
                f"- {row['period']} {row['scenario']} r{row['realization']}: "
                f"median p99 ratio {row.get('p99_ratio_median', math.nan):.4f}, "
                f"median max ratio {row.get('max_ratio_median', math.nan):.4f}, "
                f"median changed fraction {row.get('changed_fraction_median', math.nan):.4f}"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--input-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = args.input_dir or args.results_dir
    perturbation = _read_first_existing([
        results_dir / "perturbation_audit_full.csv",
        results_dir / "perturbation_summary.csv",
    ])
    summary = _read_first_existing([
        results_dir / "scenario_metric_summary.csv",
        results_dir / "metrics_summary.csv",
    ])
    per_basin = _read_first_existing([
        results_dir / "per_basin_metrics.csv",
        results_dir / "per_basin_metric_sensitivity.csv",
    ])
    event_metrics = _read_first_existing([
        results_dir / "event_metrics.csv",
        results_dir / "event_metric_sensitivity.csv",
    ])
    event_summary = _read_csv(results_dir / "event_summary.csv")

    perturbation_audit = _perturbation_audit(perturbation)
    metric_shifts = _metric_shift_rows(summary, SUMMARY_METRICS, ["period", "run_label"])
    metric_shift_summary = _shift_summary(metric_shifts)
    event_shifts = _metric_shift_rows(event_summary, EVENT_METRICS, ["period", "run_label", "threshold_type"])
    event_shift_summary = _shift_summary(event_shifts)
    per_basin_sensitivity = _with_metric_deltas(
        per_basin,
        ["q50_nse", "q50_kge", "q50_mae", "q50_rmse", "q50_bias", "mean_pinball",
         "basin_p99_peak_q50_abs_error", "q95_upper_miss_rate"],
        ["period", "run_label", "basin_id"],
    )
    event_metric_sensitivity = _with_metric_deltas(
        event_metrics,
        ["q50_abs_error_at_peak", "event_pinball_q050", "event_pinball_q090", "event_pinball_q095",
         "q05_q95_coverage", "q95_upper_miss", "q05_q95_width_at_peak"],
        ["period", "run_label", "event_id"],
    )
    ranking = _ranking_rows(summary, [metric for metric in SUMMARY_METRICS if metric in summary.columns])
    event_ranking = _ranking_rows(event_summary, [metric for metric in EVENT_METRICS if metric in event_summary.columns])
    ranking_sensitivity = _ranking_summary(pd.concat([ranking, event_ranking], ignore_index=True)
                                           if not ranking.empty or not event_ranking.empty else pd.DataFrame())
    stochastic_summary = _stochastic_realization_summary(metric_shifts)

    _write_csv(results_dir / "perturbation_audit_by_scenario.csv", perturbation_audit)
    _write_csv(results_dir / "perturbation_audit_full.csv", perturbation)
    _write_csv(results_dir / "metric_sensitivity_deltas.csv", metric_shifts)
    _write_csv(results_dir / "metric_sensitivity_summary.csv", metric_shift_summary)
    _write_csv(results_dir / "per_basin_metric_sensitivity.csv", per_basin_sensitivity)
    _write_csv(results_dir / "event_metric_sensitivity.csv", event_metric_sensitivity)
    _write_csv(results_dir / "event_sensitivity_deltas.csv", event_shifts)
    _write_csv(results_dir / "event_sensitivity_summary.csv", event_shift_summary)
    _write_csv(results_dir / "ranking_changes.csv", ranking)
    _write_csv(results_dir / "event_ranking_changes.csv", event_ranking)
    _write_csv(results_dir / "ranking_sensitivity.csv", ranking_sensitivity)
    _write_csv(results_dir / "stochastic_realization_summary.csv", stochastic_summary)
    _write_markdown(
        results_dir / "audit_summary.md",
        perturbation_audit,
        metric_shift_summary,
        event_shift_summary,
        pd.concat([ranking, event_ranking], ignore_index=True) if not ranking.empty or not event_ranking.empty else pd.DataFrame(),
    )
    _write_observation_summary(
        results_dir / "observation_uncertainty_summary.md",
        _threshold_wording(results_dir),
        metric_shift_summary,
        event_shift_summary,
        ranking_sensitivity,
        stochastic_summary,
        perturbation_audit,
        event_summary,
    )

    print("wrote audit files under", results_dir)


if __name__ == "__main__":
    main()
