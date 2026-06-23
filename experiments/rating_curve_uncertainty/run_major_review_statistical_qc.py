"""Staged statistical QC for the rating-curve major-review corrections.

The runner uses existing prediction caches and cached perturbation outputs. It
does not write into full_eval directories, prediction caches, raw data, or the
manuscript repository.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ruamel.yaml import YAML


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_observation_uncertainty import (  # noqa: E402
    DEFAULT_SCENARIO_FILE,
    RunData,
    _apply_scenario,
    _load_scenario_config,
    _overall_metrics,
    _per_basin_metrics,
)
from evaluate_observation_uncertainty_from_cache import (  # noqa: E402
    TargetCache,
    _compute_thresholds,
    _event_cache_arrays,
    _event_metrics_from_target_cache,
    _event_summary,
    _load_cached_run,
    _read_cache_registry,
)


RESULTS_ROOT = REPO_ROOT / "experiments" / "results" / "rating_curve_uncertainty"
FIGURES_ROOT = REPO_ROOT / "experiments" / "figures" / "rating_curve_uncertainty"
FULL_EVAL = RESULTS_ROOT / "full_eval_ensemble"
PREDICTION_CACHE = RESULTS_ROOT / "prediction_cache"
DEFAULT_ANALYSIS_DIR = RESULTS_ROOT / "major_review_qc" / "analysis"
DEFAULT_FIGURE_DIR = FIGURES_ROOT / "major_review_qc"

POINT_MODEL = "standard_cudalstm_ensemble"
QUANTILE_MODEL = "classicallstm_ensemble"
EXPECTED_MODELS = {POINT_MODEL, QUANTILE_MODEL}
SCENARIOS = [
    "tail_flatten_20",
    "tail_amplify_20",
    "tail_amplify_50",
    "tail_stochastic_moderate",
    "tail_stochastic_strong",
]
STOCHASTIC_SCENARIOS = {"tail_stochastic_moderate", "tail_stochastic_strong"}
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20260622
NEAR_ZERO = 1.0e-12

MODEL_LABEL = {
    POINT_MODEL: "Deterministic LSTM",
    QUANTILE_MODEL: "Quantile LSTM",
    "central_prediction_pooled": "Pooled central prediction",
}
PREDICTION_LABEL = {
    POINT_MODEL: "point prediction",
    QUANTILE_MODEL: "q0.50",
    "central_prediction_pooled": "central prediction",
}

AGGREGATE_SPECS = [
    {
        "metric": "q50_nse_delta_from_original",
        "metric_key": "q50_nse",
        "metric_label": "NSE shift",
        "unit": "",
        "models": [POINT_MODEL, QUANTILE_MODEL],
        "required": True,
    },
    {
        "metric": "q50_mae_delta_from_original",
        "metric_key": "q50_mae",
        "metric_label": "MAE shift",
        "unit": "mm d^-1",
        "models": [POINT_MODEL, QUANTILE_MODEL],
        "required": False,
    },
    {
        "metric": "mean_pinball_delta_from_original",
        "metric_key": "mean_pinball",
        "metric_label": "Mean pinball shift",
        "unit": "mm d^-1",
        "models": [QUANTILE_MODEL],
        "required": True,
    },
]
EVENT_SPECS = [
    {
        "metric": "q50_abs_error_at_peak_delta_from_original",
        "metric_key": "peak_q50_error",
        "metric_label": "Peak error shift",
        "unit": "mm d^-1",
        "models": [POINT_MODEL, QUANTILE_MODEL],
        "required": True,
    },
    {
        "metric": "event_pinball_q095_delta_from_original",
        "metric_key": "event_pinball_q095",
        "metric_label": "q0.95 event pinball shift",
        "unit": "mm d^-1",
        "models": [QUANTILE_MODEL],
        "required": True,
    },
]

ANALYSIS_OUTPUTS = [
    "model_specific_metric_summary.csv",
    "model_specific_cdf_population.csv",
    "model_specific_event_summary.csv",
    "bootstrap_main_metric_shifts.csv",
    "bootstrap_model_specific_shifts.csv",
    "bootstrap_regional_medians.csv",
    "bootstrap_spearman_correlations.csv",
    "stochastic_realization_spread.csv",
    "stochastic_realization_assessment.md",
    "quantile_crossing_audit.csv",
    "quantile_crossing_report.md",
    "perturbation_qc.csv",
    "perturbation_monotonicity_audit.csv",
    "perturbation_qc_report.md",
    "regional_normalization_sensitivity.csv",
    "regional_normalization_rank_summary.csv",
    "regional_normalization_report.md",
]
ACTIVATION_OUTPUTS = [
    "activation_threshold_sensitivity.csv",
    "activation_threshold_sensitivity_report.md",
]
FIGURE_OUTPUTS = [
    "aggregate_nse_shift_by_model.pdf",
    "aggregate_nse_shift_by_model.png",
    "aggregate_mean_pinball_shift_quantile.pdf",
    "aggregate_mean_pinball_shift_quantile.png",
    "event_peak_error_shift_by_model.pdf",
    "event_peak_error_shift_by_model.png",
    "event_q095_pinball_shift_quantile.pdf",
    "event_q095_pinball_shift_quantile.png",
    "regional_normalization_sensitivity.pdf",
    "regional_normalization_sensitivity.png",
    "stochastic_realization_spread.pdf",
    "stochastic_realization_spread.png",
]


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


def ensure_allowed(path: Path, allowed_roots: list[Path]) -> None:
    resolved = path.resolve()
    if not any(resolved == root.resolve() or root.resolve() in resolved.parents for root in allowed_roots):
        raise ValueError(f"Refusing to write outside staged roots: {path}")


def check_outputs(paths: Iterable[Path], overwrite: bool) -> None:
    existing = [path for path in paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Refusing to overwrite staged outputs without --overwrite: "
            + ", ".join(rel(path) for path in existing)
        )


def write_df(path: Path, df: pd.DataFrame, overwrite: bool, allowed_roots: list[Path]) -> None:
    ensure_allowed(path, allowed_roots)
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def write_text(path: Path, text: str, overwrite: bool, allowed_roots: list[Path]) -> None:
    ensure_allowed(path, allowed_roots)
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def finite_series(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric[np.isfinite(numeric)]


def validate_source_values(per_basin: pd.DataFrame, event: pd.DataFrame) -> None:
    models = set(per_basin["model"].dropna().astype(str).unique()) | set(event["model"].dropna().astype(str).unique())
    unexpected = models - EXPECTED_MODELS
    if unexpected:
        raise ValueError(f"Unexpected model values in full_eval ensemble sources: {sorted(unexpected)}")
    scenarios = set(per_basin["scenario"].dropna().astype(str).unique()) | set(event["scenario"].dropna().astype(str).unique())
    allowed = set(SCENARIOS) | {"original"}
    unexpected_scenarios = scenarios - allowed
    if unexpected_scenarios:
        raise ValueError(f"Unexpected scenario values: {sorted(unexpected_scenarios)}")


def collapse_aggregate_population(per_basin: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for spec in AGGREGATE_SPECS:
        subset = per_basin[
            (per_basin["period"] == "test")
            & (per_basin["scenario"].isin(SCENARIOS))
            & (per_basin["model"].isin(spec["models"]))
        ].copy()
        grouped = (
            subset.groupby(["scenario", "model", "basin_id"], dropna=False)
            .agg(
                value=(spec["metric"], "median"),
                source_rows=(spec["metric"], "size"),
                source_finite_rows=(spec["metric"], lambda value: int(np.isfinite(pd.to_numeric(value, errors="coerce")).sum())),
                realization_count=("realization", "nunique"),
            )
            .reset_index()
        )
        grouped["metric"] = spec["metric"]
        grouped["metric_key"] = spec["metric_key"]
        grouped["metric_label"] = spec["metric_label"]
        grouped["unit"] = spec["unit"]
        grouped["metric_family"] = "aggregate"
        grouped["required_panel"] = bool(spec["required"])
        grouped["model_label"] = grouped["model"].map(MODEL_LABEL)
        grouped["prediction_label"] = grouped["model"].map(PREDICTION_LABEL)
        grouped["one_row_represents"] = "basin-model-scenario; stochastic realizations collapsed by median"
        rows.append(grouped)
    out = pd.concat(rows, ignore_index=True)
    bad = out[(out["metric_key"] == "mean_pinball") & (out["model"] != QUANTILE_MODEL)]
    if not bad.empty:
        raise AssertionError("Deterministic rows entered mean-pinball aggregate population.")
    return out


def collapse_event_population(event: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for spec in EVENT_SPECS:
        subset = event[
            (event["period"] == "test")
            & (event["scenario"].isin(SCENARIOS))
            & (event["model"].isin(spec["models"]))
        ].copy()
        basin_realization = (
            subset.groupby(["scenario", "model", "realization", "basin_id"], dropna=False)
            .agg(
                value=(spec["metric"], "mean"),
                event_count=("event_id", "nunique"),
                source_finite_rows=(spec["metric"], lambda value: int(np.isfinite(pd.to_numeric(value, errors="coerce")).sum())),
            )
            .reset_index()
        )
        grouped = (
            basin_realization.groupby(["scenario", "model", "basin_id"], dropna=False)
            .agg(
                value=("value", "median"),
                source_rows=("value", "size"),
                source_finite_rows=("source_finite_rows", "sum"),
                realization_count=("realization", "nunique"),
                event_count=("event_count", "sum"),
            )
            .reset_index()
        )
        grouped["metric"] = spec["metric"]
        grouped["metric_key"] = spec["metric_key"]
        grouped["metric_label"] = spec["metric_label"]
        grouped["unit"] = spec["unit"]
        grouped["metric_family"] = "event"
        grouped["required_panel"] = bool(spec["required"])
        grouped["model_label"] = grouped["model"].map(MODEL_LABEL)
        grouped["prediction_label"] = grouped["model"].map(PREDICTION_LABEL)
        grouped["one_row_represents"] = "basin-model-scenario; events averaged within basin-realization, stochastic realizations collapsed by median"
        rows.append(grouped)
    return pd.concat(rows, ignore_index=True)


def summarize_population(pop: pd.DataFrame, aggregation: str) -> pd.DataFrame:
    rows = []
    for keys, group in pop.groupby(["model", "metric_key", "scenario"], dropna=False):
        model, metric, scenario = keys
        values = finite_series(group["value"])
        rows.append(
            {
                "model": model,
                "model_label": MODEL_LABEL.get(str(model), str(model)),
                "prediction_label": PREDICTION_LABEL.get(str(model), ""),
                "metric": metric,
                "metric_label": str(group["metric_label"].iloc[0]),
                "scenario": scenario,
                "estimate": float(values.median()) if len(values) else math.nan,
                "mean": float(values.mean()) if len(values) else math.nan,
                "q25": float(values.quantile(0.25)) if len(values) else math.nan,
                "q75": float(values.quantile(0.75)) if len(values) else math.nan,
                "n_basins": int(group["basin_id"].nunique()),
                "n_finite": int(len(values)),
                "unit": str(group["unit"].iloc[0]),
                "aggregation": aggregation,
            }
        )
    return pd.DataFrame(rows).sort_values(["metric", "model", "scenario"]).reset_index(drop=True)


def bootstrap_medians(pop: pd.DataFrame, *, seed: int, replicates: int, aggregation: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    basins = np.array(sorted(pop["basin_id"].astype(str).unique()))
    basin_index = {basin: idx for idx, basin in enumerate(basins)}
    sampled = rng.integers(0, len(basins), size=(replicates, len(basins)))
    rows = []
    for keys, group in pop.groupby(["model", "metric_key", "scenario"], dropna=False):
        model, metric, scenario = keys
        arr = np.full(len(basins), np.nan, dtype=np.float64)
        for row in group[["basin_id", "value"]].itertuples(index=False):
            arr[basin_index[str(row.basin_id)]] = float(row.value)
        boot = np.nanmedian(arr[sampled], axis=1)
        finite_boot = boot[np.isfinite(boot)]
        values = arr[np.isfinite(arr)]
        rows.append(
            {
                "model": model,
                "model_label": MODEL_LABEL.get(str(model), str(model)),
                "prediction_label": PREDICTION_LABEL.get(str(model), ""),
                "metric": metric,
                "metric_label": str(group["metric_label"].iloc[0]),
                "scenario": scenario,
                "estimate": float(np.nanmedian(values)) if values.size else math.nan,
                "ci_lower": float(np.nanquantile(finite_boot, 0.025)) if finite_boot.size else math.nan,
                "ci_upper": float(np.nanquantile(finite_boot, 0.975)) if finite_boot.size else math.nan,
                "n_basins": int(np.isfinite(arr).sum()),
                "bootstrap_replicates": replicates,
                "bootstrap_seed": seed,
                "aggregation": aggregation,
                "unit": str(group["unit"].iloc[0]),
            }
        )
    return pd.DataFrame(rows).sort_values(["metric", "model", "scenario"]).reset_index(drop=True)


def stochastic_realization_spread(per_basin: pd.DataFrame, event: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    rows: list[dict[str, Any]] = []
    realization_rows: list[dict[str, Any]] = []
    for spec in AGGREGATE_SPECS:
        subset = per_basin[
            (per_basin["period"] == "test")
            & (per_basin["scenario"].isin(STOCHASTIC_SCENARIOS))
            & (per_basin["model"].isin(spec["models"]))
        ]
        for keys, group in subset.groupby(["scenario", "model", "realization"], dropna=False):
            scenario, model, realization = keys
            realization_rows.append(
                {
                    "scenario": scenario,
                    "model": model,
                    "metric": spec["metric_key"],
                    "metric_label": spec["metric_label"],
                    "realization": realization,
                    "median": float(finite_series(group[spec["metric"]]).median()),
                    "unit": spec["unit"],
                }
            )
    for spec in EVENT_SPECS:
        subset = event[
            (event["period"] == "test")
            & (event["scenario"].isin(STOCHASTIC_SCENARIOS))
            & (event["model"].isin(spec["models"]))
        ]
        basin_realization = (
            subset.groupby(["scenario", "model", "realization", "basin_id"], dropna=False)[spec["metric"]]
            .mean()
            .reset_index(name="basin_value")
        )
        for keys, group in basin_realization.groupby(["scenario", "model", "realization"], dropna=False):
            scenario, model, realization = keys
            realization_rows.append(
                {
                    "scenario": scenario,
                    "model": model,
                    "metric": spec["metric_key"],
                    "metric_label": spec["metric_label"],
                    "realization": realization,
                    "median": float(finite_series(group["basin_value"]).median()),
                    "unit": spec["unit"],
                }
            )
    realization_df = pd.DataFrame(realization_rows)
    for keys, group in realization_df.groupby(["scenario", "model", "metric"], dropna=False):
        scenario, model, metric = keys
        values = finite_series(group["median"])
        rows.append(
            {
                "scenario": scenario,
                "model": model,
                "model_label": MODEL_LABEL.get(str(model), str(model)),
                "prediction_label": PREDICTION_LABEL.get(str(model), ""),
                "metric": metric,
                "metric_label": str(group["metric_label"].iloc[0]),
                "realization_count": int(group["realization"].nunique()),
                "minimum": float(values.min()) if len(values) else math.nan,
                "maximum": float(values.max()) if len(values) else math.nan,
                "median": float(values.median()) if len(values) else math.nan,
                "iqr": float(values.quantile(0.75) - values.quantile(0.25)) if len(values) else math.nan,
                "unit": str(group["unit"].iloc[0]),
            }
        )
    spread = pd.DataFrame(rows).sort_values(["metric", "model", "scenario"]).reset_index(drop=True)

    stability_rows = []
    for keys, group in realization_df.groupby(["model", "metric"], dropna=False):
        model, metric = keys
        wide = group.pivot_table(index="realization", columns="scenario", values="median", aggfunc="first")
        if STOCHASTIC_SCENARIOS.issubset(wide.columns):
            stable = (wide["tail_stochastic_strong"].abs() >= wide["tail_stochastic_moderate"].abs()).sum()
            total = wide[["tail_stochastic_strong", "tail_stochastic_moderate"]].dropna().shape[0]
            stability_rows.append((model, metric, stable, total))
    stable_all = all(stable == total and total == 5 for _, _, stable, total in stability_rows)
    direction_rows = []
    for keys, group in realization_df.groupby(["scenario", "model", "metric"], dropna=False):
        scenario, model, metric = keys
        medians = finite_series(group["median"])
        same_sign = bool((medians >= 0).all() or (medians <= 0).all())
        direction_rows.append((scenario, model, metric, same_sign))
    same_direction = all(item[-1] for item in direction_rows)
    assessment = [
        "# Stochastic Realization Assessment",
        "",
        f"- Each stochastic scenario has {int(realization_df['realization'].nunique())} stored realizations.",
        f"- Scenario-order stability, using absolute median shift and paired realization ids, is {'stable for all audited model-metric pairs' if stable_all else 'not stable for every audited model-metric pair'}.",
        f"- Direction stability across the five realizations is {'consistent for all audited scenario-model-metric groups' if same_direction else 'not consistent for every group'}.",
        "- Five realizations appear adequate for qualitative direction/order statements only where both checks above are stable; interval statements should still use the basin bootstrap rather than treating realizations as independent basin samples.",
        "",
        "## Pairwise Strong-Versus-Moderate Stability",
        "",
        "| model | metric | strong >= moderate by absolute shift | paired realizations |",
        "|---|---|---:|---:|",
    ]
    for model, metric, stable, total in stability_rows:
        assessment.append(f"| {model} | {metric} | {stable} | {total} |")
    return spread, "\n".join(assessment) + "\n"


def quantile_crossing_audit() -> tuple[pd.DataFrame, str]:
    rows = []
    required = ["q005", "q010", "q050", "q090", "q095"]
    for metadata_path in sorted(PREDICTION_CACHE.glob("*classicallstm*seed*.json")):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("model_family") != "quantile":
            continue
        cache_path = REPO_ROOT / str(metadata_path.with_suffix(".npz"))
        with np.load(cache_path, allow_pickle=False) as arrays:
            if not all(name in arrays.files for name in required):
                continue
            stack = np.column_stack([np.asarray(arrays[name], dtype=np.float64) for name in required])
            finite = np.all(np.isfinite(stack), axis=1)
            crossing = np.any(stack[:, :-1] > stack[:, 1:], axis=1) & finite
            basin_id = np.asarray([str(value) for value in arrays["basin_id"]])
            affected = set(basin_id[crossing])
            rows.append(
                {
                    "period": metadata["period"],
                    "model": metadata["model_name"],
                    "seed": metadata["seed"],
                    "level": "ensemble" if str(metadata["seed"]) == "ensemble" else "seed",
                    "cache_file": rel(cache_path),
                    "sample_count": int(stack.shape[0]),
                    "finite_sample_count": int(finite.sum()),
                    "crossing_basin_days": int(crossing.sum()),
                    "crossing_frequency": float(crossing.sum() / finite.sum()) if finite.sum() else math.nan,
                    "affected_basins": int(len(affected)),
                    "quantile_order": "q05 <= q10 <= q50 <= q90 <= q95",
                }
            )
    df = pd.DataFrame(rows).sort_values(["period", "level", "seed"]).reset_index(drop=True)
    max_frequency = float(df["crossing_frequency"].max()) if not df.empty else math.nan
    report = [
        "# Quantile Crossing Audit",
        "",
        f"- Checked {len(df)} seed-level or ensemble-level quantile caches for q05 <= q10 <= q50 <= q90 <= q95.",
        f"- Maximum crossing frequency: {max_frequency:.8g}.",
        "- Predictions were not altered.",
        "- No crossing correction is applied by the scoring code before reliability or pinball evaluation; cached predictions are used as stored. The ensemble cache builder checks monotonicity after averaging, but this QC did not modify any arrays.",
    ]
    return df, "\n".join(report) + "\n"


def observed_period_thresholds() -> pd.DataFrame:
    path = FULL_EVAL / "target_cache" / "test__original__r000.npz"
    with np.load(path, allow_pickle=False) as arrays:
        basin_id = np.asarray([str(value) for value in arrays["basin_id"]])
        observed = np.asarray(arrays["observed_q_mm_d"], dtype=np.float64)
    rows = []
    for basin in sorted(set(basin_id)):
        values = observed[(basin_id == basin) & np.isfinite(observed)]
        rows.append(
            {
                "basin_id": basin.zfill(8),
                "observed_q95": float(np.percentile(values, 95)) if values.size else math.nan,
                "observed_q99": float(np.percentile(values, 99)) if values.size else math.nan,
            }
        )
    return pd.DataFrame(rows)


def target_signature(npz_path: Path) -> str:
    with np.load(npz_path, allow_pickle=False) as arrays:
        digest = hashlib.sha256()
        digest.update(np.asarray(arrays["target_q_mm_d"], dtype=np.float64).tobytes())
        digest.update(np.asarray(arrays["basin_id"]).astype(str).tobytes())
        digest.update(np.asarray(arrays["date"]).astype(str).tobytes())
    return digest.hexdigest()


def perturbation_qc() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    scenario_yaml = YAML(typ="safe").load(DEFAULT_SCENARIO_FILE.read_text(encoding="utf-8"))
    eps = float(scenario_yaml.get("eps", 1.0e-6))
    thresholds = pd.read_csv(FULL_EVAL / "training_thresholds.csv")
    test_thresholds = thresholds[thresholds["period"] == "test"].copy()
    if test_thresholds.empty:
        test_thresholds = thresholds.copy()
    q80 = pd.to_numeric(test_thresholds["q80"], errors="coerce")
    q99 = pd.to_numeric(test_thresholds["q99"], errors="coerce")
    degenerate_pairs = int(((q99 <= q80) & np.isfinite(q80) & np.isfinite(q99)).sum())
    nonfinite_pairs = int((~np.isfinite(q80) | ~np.isfinite(q99)).sum())

    audit = pd.read_csv(FULL_EVAL / "perturbation_audit_full.csv")
    rows = []
    mono_rows = []
    target_rows = []
    job = pd.read_csv(FULL_EVAL / "job_registry.csv")
    shared_target_cache = bool(job["score_from_target_cache"].astype(str).str.lower().eq("true").all())

    for npz_path in sorted((FULL_EVAL / "target_cache").glob("test__*.npz")):
        stem = npz_path.stem
        scenario = stem.replace("test__", "").rsplit("__r", 1)[0]
        realization = int(stem.rsplit("__r", 1)[1])
        with np.load(npz_path, allow_pickle=False) as arrays:
            observed = np.asarray(arrays["observed_q_mm_d"], dtype=np.float64)
            target = np.asarray(arrays["target_q_mm_d"], dtype=np.float64)
            basin_id = np.asarray([str(value) for value in arrays["basin_id"]])
        finite = np.isfinite(observed) & np.isfinite(target)
        changed = finite & (np.abs(target - observed) > 1.0e-12)
        positive = finite & (observed > 0)
        multiplier = np.divide(target[positive], observed[positive], out=np.full(int(positive.sum()), np.nan), where=observed[positive] != 0)
        zero = finite & (observed == 0)
        target_zero_mismatch = int(np.sum(zero & (target != 0)))
        negative_after = int(np.sum(finite & (target < 0)))
        clipped_to_zero = int(np.sum(finite & (observed > 0) & (target == 0)))
        for basin in sorted(set(basin_id)):
            mask = finite & (basin_id == basin)
            obs_b = observed[mask]
            tgt_b = target[mask]
            order = np.argsort(obs_b, kind="mergesort")
            diffs = np.diff(tgt_b[order])
            violations = diffs < -1.0e-10
            mono_rows.append(
                {
                    "scenario": scenario,
                    "realization": realization,
                    "basin_id": basin,
                    "n_points": int(obs_b.size),
                    "monotonicity_violations": int(violations.sum()),
                    "max_negative_drop": float(diffs[violations].min()) if np.any(violations) else 0.0,
                }
            )
        scenario_audit = audit[(audit["period"] == "test") & (audit["scenario"] == scenario) & (audit["realization"] == realization)]
        rows.append(
            {
                "scenario": scenario,
                "realization": realization,
                "epsilon": eps,
                "basin_count": int(len(set(basin_id))),
                "finite_basin_days": int(finite.sum()),
                "modified_basin_days": int(changed.sum()),
                "modified_fraction": float(changed.sum() / finite.sum()) if finite.sum() else math.nan,
                "changed_fraction_mean_from_audit": float(pd.to_numeric(scenario_audit["changed_fraction"], errors="coerce").mean()) if not scenario_audit.empty else math.nan,
                "exact_zero_original_count": int(zero.sum()),
                "exact_zero_preservation_failures": target_zero_mismatch,
                "negative_values_after_clipping": negative_after,
                "positive_values_clipped_to_zero": clipped_to_zero,
                "degenerate_q80_q99_pairs": degenerate_pairs,
                "nonfinite_q80_q99_pairs": nonfinite_pairs,
                "min_multiplier_positive_flows": float(np.nanmin(multiplier)) if multiplier.size else math.nan,
                "max_multiplier_positive_flows": float(np.nanmax(multiplier)) if multiplier.size else math.nan,
                "target_cache_signature": target_signature(npz_path),
                "stochastic_targets_shared_across_models": shared_target_cache,
            }
        )
        target_rows.append((scenario, realization, target_signature(npz_path)))
    mono = pd.DataFrame(mono_rows)
    qc = pd.DataFrame(rows).sort_values(["scenario", "realization"]).reset_index(drop=True)
    deterministic_violations = int(
        mono[mono["scenario"].isin(["original", "tail_flatten_20", "tail_amplify_20", "tail_amplify_50"])]
        ["monotonicity_violations"]
        .sum()
    )
    stochastic_violations = int(
        mono[mono["scenario"].isin(STOCHASTIC_SCENARIOS)]["monotonicity_violations"].sum()
    )
    report = [
        "# Perturbation QC Report",
        "",
        f"- Epsilon verified from scenario YAML: {eps}.",
        f"- Degenerate Q0.80/Q0.99 training-threshold pairs: {degenerate_pairs}.",
        f"- Nonfinite Q0.80/Q0.99 training-threshold pairs: {nonfinite_pairs}.",
        f"- Exact-zero preservation failures across target caches: {int(qc['exact_zero_preservation_failures'].sum())}.",
        f"- Negative target values after clipping: {int(qc['negative_values_after_clipping'].sum())}.",
        f"- Positive original values clipped to exactly zero in cached targets: {int(qc['positive_values_clipped_to_zero'].sum())}.",
        f"- Deterministic monotonicity violations by basin/day sort: {deterministic_violations}.",
        f"- Stochastic monotonicity violations by basin/day sort: {stochastic_violations}; these are expected possible consequences of event-specific random amplitudes.",
        f"- Identical stochastic targets are shared across models through target-cache scoring: {shared_target_cache}.",
    ]
    return qc, mono, "\n".join(report) + "\n"


def regional_normalization(event: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    assignments = pd.read_csv(FULL_EVAL / "regional_basin_assignments.csv", dtype={"basin_id": str})
    assignments["basin_id"] = assignments["basin_id"].astype(str).str.zfill(8)
    thresholds = observed_period_thresholds()
    amp = event[
        (event["period"] == "test")
        & (event["scenario"] == "tail_amplify_50")
        & (event["model"].isin([POINT_MODEL, QUANTILE_MODEL]))
    ].copy()
    amp["basin_id"] = amp["basin_id"].astype(str).str.zfill(8)
    original = event[
        (event["period"] == "test")
        & (event["scenario"] == "original")
        & (event["model"].isin([POINT_MODEL, QUANTILE_MODEL]))
    ].copy()
    original["basin_id"] = original["basin_id"].astype(str).str.zfill(8)
    shift = (
        amp.groupby(["model", "basin_id"], dropna=False)["q50_abs_error_at_peak_delta_from_original"]
        .mean()
        .abs()
        .reset_index(name="absolute_shift")
    )
    baseline = (
        original.groupby(["model", "basin_id"], dropna=False)
        .agg(
            median_event_peak=("observed_peak", "median"),
            baseline_peak_error=("q50_abs_error_at_peak", "mean"),
        )
        .reset_index()
    )
    base = shift.merge(baseline, on=["model", "basin_id"], how="left")
    base = base.merge(thresholds, on="basin_id", how="left")
    base = base.merge(assignments[["basin_id", "region", "region_id"]], on="basin_id", how="left")

    denominators = {
        "absolute_shift": ("none", None),
        "shift_div_q99": ("observed_q99", "observed_q99"),
        "shift_div_q99_minus_q95": ("observed_q99_minus_q95", None),
        "shift_div_median_event_peak": ("median_event_peak", "median_event_peak"),
        "shift_div_baseline_peak_error": ("baseline_peak_error", "baseline_peak_error"),
    }
    rows = []
    for row in base.to_dict("records"):
        q99_minus_q95 = float(row["observed_q99"]) - float(row["observed_q95"])
        for norm, (denom_name, source_col) in denominators.items():
            if norm == "absolute_shift":
                denom = 1.0
            elif norm == "shift_div_q99_minus_q95":
                denom = q99_minus_q95
            else:
                denom = float(row[source_col]) if source_col else math.nan
            excluded = not np.isfinite(denom) or abs(denom) <= NEAR_ZERO
            rows.append(
                {
                    "model": row["model"],
                    "model_label": MODEL_LABEL.get(str(row["model"]), str(row["model"])),
                    "prediction_label": PREDICTION_LABEL.get(str(row["model"]), ""),
                    "basin_id": str(row["basin_id"]),
                    "region": row["region"],
                    "region_id": row["region_id"],
                    "scenario": "tail_amplify_50",
                    "normalization": norm,
                    "denominator": denom_name,
                    "absolute_shift": row["absolute_shift"],
                    "denominator_value": denom if norm != "absolute_shift" else math.nan,
                    "normalized_value": float(row["absolute_shift"]) if norm == "absolute_shift" else (float(row["absolute_shift"]) / denom if not excluded else math.nan),
                    "excluded": bool(excluded and norm != "absolute_shift"),
                    "exclude_reason": "zero_or_nonfinite_denominator" if excluded and norm != "absolute_shift" else "",
                    "observed_q99": row["observed_q99"],
                }
            )
    basin_norm = pd.DataFrame(rows)
    summary = (
        basin_norm[~basin_norm["excluded"]]
        .groupby(["model", "normalization", "region"], dropna=False)
        .agg(
            regional_median=("normalized_value", "median"),
            n_basins=("basin_id", "nunique"),
            observed_q99_median=("observed_q99", "median"),
        )
        .reset_index()
    )
    ranks = []
    for keys, group in summary.groupby(["model", "normalization"], dropna=False):
        model, norm = keys
        ranked = group.sort_values("regional_median", ascending=False).reset_index(drop=True)
        ranked["rank_descending_sensitivity"] = np.arange(1, len(ranked) + 1)
        region7 = ranked[ranked["region"] == "Region 7"]
        excluded = basin_norm[(basin_norm["model"] == model) & (basin_norm["normalization"] == norm) & (basin_norm["excluded"])]
        ranks.append(
            {
                "model": model,
                "model_label": MODEL_LABEL.get(str(model), str(model)),
                "normalization": norm,
                "region7_rank_descending_sensitivity": int(region7["rank_descending_sensitivity"].iloc[0]) if not region7.empty else math.nan,
                "region_count": int(len(ranked)),
                "region7_median": float(region7["regional_median"].iloc[0]) if not region7.empty else math.nan,
                "excluded_basins": int(excluded["basin_id"].nunique()),
                "spearman_with_q99": spearman_corr(
                    basin_norm[
                        (basin_norm["model"] == model)
                        & (basin_norm["normalization"] == norm)
                        & (~basin_norm["excluded"])
                    ]["normalized_value"],
                    basin_norm[
                        (basin_norm["model"] == model)
                        & (basin_norm["normalization"] == norm)
                        & (~basin_norm["excluded"])
                    ]["observed_q99"],
                ),
            }
        )
    rank_df = pd.DataFrame(ranks).sort_values(["model", "normalization"]).reset_index(drop=True)
    report_lines = [
        "# Regional Normalization Sensitivity",
        "",
        "Amplify 50% peak-error sensitivity was compared across five denominators. Rank 1 means the largest regional median sensitivity.",
        "",
        "| model | normalization | Region 7 rank | Region 7 median | excluded basins | Spearman with Q0.99 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in rank_df.to_dict("records"):
        report_lines.append(
            f"| {row['model']} | {row['normalization']} | {row['region7_rank_descending_sensitivity']} | {row['region7_median']:.6g} | {row['excluded_basins']} | {row['spearman_with_q99']:.6g} |"
        )
    return basin_norm, rank_df, "\n".join(report_lines) + "\n"


def spearman_corr(x: Iterable[Any], y: Iterable[Any]) -> float:
    frame = pd.DataFrame({"x": pd.to_numeric(pd.Series(x), errors="coerce"), "y": pd.to_numeric(pd.Series(y), errors="coerce")}).dropna()
    if len(frame) < 3:
        return math.nan
    return float(frame["x"].rank().corr(frame["y"].rank()))


def bootstrap_regional_medians(regional: pd.DataFrame, *, seed: int, replicates: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 101)
    rows = []
    valid = regional[~regional["excluded"]].copy()
    for keys, group in valid.groupby(["model", "normalization", "region"], dropna=False):
        model, normalization, region = keys
        values = pd.to_numeric(group["normalized_value"], errors="coerce").dropna().to_numpy(dtype=np.float64)
        if values.size == 0:
            continue
        sampled = rng.integers(0, len(values), size=(replicates, len(values)))
        boot = np.median(values[sampled], axis=1)
        rows.append(
            {
                "model": model,
                "metric": f"regional_{normalization}",
                "scenario": "tail_amplify_50",
                "region": region,
                "estimate": float(np.median(values)),
                "ci_lower": float(np.quantile(boot, 0.025)),
                "ci_upper": float(np.quantile(boot, 0.975)),
                "n_basins": int(values.size),
                "bootstrap_replicates": replicates,
                "bootstrap_seed": seed,
                "aggregation": "regional median over basin-level normalized peak-error sensitivity; basin-cluster bootstrap within region",
            }
        )
    return pd.DataFrame(rows).sort_values(["model", "metric", "region"]).reset_index(drop=True)


def bootstrap_spearman(regional: pd.DataFrame, *, seed: int, replicates: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 202)
    rows = []
    valid = regional[~regional["excluded"]].copy()
    for keys, group in valid.groupby(["model", "normalization"], dropna=False):
        model, normalization = keys
        frame = group[["basin_id", "normalized_value", "observed_q99"]].dropna()
        if len(frame) < 3:
            continue
        values = frame["normalized_value"].to_numpy(dtype=np.float64)
        q99 = frame["observed_q99"].to_numpy(dtype=np.float64)
        sampled = rng.integers(0, len(frame), size=(replicates, len(frame)))
        boot = np.array([spearman_corr(values[idx], q99[idx]) for idx in sampled], dtype=np.float64)
        finite = boot[np.isfinite(boot)]
        rows.append(
            {
                "model": model,
                "metric": f"spearman_{normalization}_with_q99",
                "scenario": "tail_amplify_50",
                "estimate": spearman_corr(values, q99),
                "ci_lower": float(np.quantile(finite, 0.025)) if finite.size else math.nan,
                "ci_upper": float(np.quantile(finite, 0.975)) if finite.size else math.nan,
                "n_basins": int(len(frame)),
                "bootstrap_replicates": replicates,
                "bootstrap_seed": seed,
                "aggregation": "basin-cluster bootstrap Spearman correlation with observed Q0.99",
            }
        )
    return pd.DataFrame(rows).sort_values(["model", "metric"]).reset_index(drop=True)


def ecdf(values: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    numeric = np.sort(finite_series(values).to_numpy(dtype=np.float64))
    if numeric.size == 0:
        return numeric, numeric
    y = np.arange(1, numeric.size + 1) / numeric.size
    return numeric, y


def clipped_note(values: pd.Series, lo: float, hi: float) -> str:
    numeric = finite_series(values)
    clipped = int(((numeric < lo) | (numeric > hi)).sum())
    total = int(len(numeric))
    fraction = clipped / total if total else 0.0
    return f"clipped {clipped}/{total} ({fraction:.2%})"


def save_figure(fig: plt.Figure, base_path: Path, overwrite: bool) -> None:
    for suffix, kwargs in [(".pdf", {}), (".png", {"dpi": 300})]:
        path = base_path.with_suffix(suffix)
        if path.exists() and not overwrite:
            raise FileExistsError(path)
        ensure_allowed(path, [base_path.parent])
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight", **kwargs)
        if path.stat().st_size <= 0:
            raise RuntimeError(f"Generated empty figure: {path}")


def scenario_label(name: str) -> str:
    return {
        "tail_flatten_20": "Flatten 20%",
        "tail_amplify_20": "Amplify 20%",
        "tail_amplify_50": "Amplify 50%",
        "tail_stochastic_moderate": "Stoch. moderate",
        "tail_stochastic_strong": "Stoch. strong",
    }.get(name, name)


def plot_model_cdfs(
    population: pd.DataFrame,
    metric_key: str,
    models: list[str],
    title: str,
    xlabel: str,
    xlim: tuple[float, float],
    figure_path: Path,
    overwrite: bool,
) -> None:
    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 4.0), sharey=True)
    if len(models) == 1:
        axes = [axes]
    colors = plt.cm.viridis(np.linspace(0.08, 0.92, len(SCENARIOS)))
    for ax, model in zip(axes, models):
        subset = population[(population["metric_key"] == metric_key) & (population["model"] == model)]
        for color, scenario in zip(colors, SCENARIOS):
            values = subset[subset["scenario"] == scenario]["value"]
            x, y = ecdf(values)
            ax.plot(x, y, label=scenario_label(scenario), color=color, lw=1.8)
        ax.set_title(f"{MODEL_LABEL[model]} {PREDICTION_LABEL[model]}")
        ax.set_xlim(*xlim)
        ax.set_ylim(0, 1)
        ax.grid(True, color="#d0d0d0", linewidth=0.6, alpha=0.7)
        ax.text(
            0.02,
            0.04,
            clipped_note(subset["value"], *xlim),
            transform=ax.transAxes,
            fontsize=8,
            ha="left",
            va="bottom",
        )
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel("Empirical CDF")
    axes[-1].legend(loc="lower right", fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=12)
    save_figure(fig, figure_path, overwrite)
    plt.close(fig)


def plot_regional_normalization(regional: pd.DataFrame, figure_path: Path, overwrite: bool) -> None:
    valid = regional[(~regional["excluded"]) & (regional["model"] == QUANTILE_MODEL)].copy()
    summary = (
        valid.groupby(["normalization", "region"], dropna=False)["normalized_value"]
        .median()
        .reset_index()
    )
    norms = [
        "absolute_shift",
        "shift_div_q99",
        "shift_div_q99_minus_q95",
        "shift_div_median_event_peak",
        "shift_div_baseline_peak_error",
    ]
    labels = {
        "absolute_shift": "Absolute",
        "shift_div_q99": "/ Q0.99",
        "shift_div_q99_minus_q95": "/ (Q0.99-Q0.95)",
        "shift_div_median_event_peak": "/ median peak",
        "shift_div_baseline_peak_error": "/ baseline error",
    }
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x = np.arange(len(norms))
    width = 0.1
    regions = sorted(summary["region"].dropna().unique())
    colors = plt.cm.tab10(np.linspace(0, 1, len(regions)))
    for idx, (region, color) in enumerate(zip(regions, colors)):
        vals = []
        for norm in norms:
            row = summary[(summary["normalization"] == norm) & (summary["region"] == region)]
            vals.append(float(row["normalized_value"].iloc[0]) if not row.empty else np.nan)
        offset = (idx - (len(regions) - 1) / 2) * width
        ax.plot(x + offset, vals, marker="o", lw=1.2, color=color, label=region)
    ax.set_xticks(x)
    ax.set_xticklabels([labels[n] for n in norms], rotation=20, ha="right")
    ax.set_ylabel("Regional median sensitivity")
    ax.set_title("Amplify 50% peak-error sensitivity, quantile LSTM")
    ax.grid(True, axis="y", color="#d0d0d0", linewidth=0.6, alpha=0.7)
    ax.legend(ncol=4, fontsize=8, frameon=False)
    save_figure(fig, figure_path, overwrite)
    plt.close(fig)


def plot_stochastic_spread(spread: pd.DataFrame, figure_path: Path, overwrite: bool) -> None:
    subset = spread[spread["metric"].isin(["q50_nse", "mean_pinball", "peak_q50_error", "event_pinball_q095"])].copy()
    subset["label"] = subset["model_label"] + "\n" + subset["metric"]
    labels = subset["label"].drop_duplicates().tolist()
    fig, ax = plt.subplots(figsize=(9.0, max(4.0, 0.35 * len(labels))))
    y_lookup = {label: idx for idx, label in enumerate(labels)}
    colors = {"tail_stochastic_moderate": "#4C78A8", "tail_stochastic_strong": "#F58518"}
    for row in subset.to_dict("records"):
        y = y_lookup[row["label"]] + (-0.08 if row["scenario"] == "tail_stochastic_moderate" else 0.08)
        ax.plot([row["minimum"], row["maximum"]], [y, y], color=colors[row["scenario"]], lw=1.2)
        ax.scatter([row["median"]], [y], color=colors[row["scenario"]], s=24, label=scenario_label(row["scenario"]))
    handles, labels_seen = ax.get_legend_handles_labels()
    dedup = dict(zip(labels_seen, handles))
    ax.legend(dedup.values(), dedup.keys(), frameon=False, fontsize=8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.axvline(0, color="#333333", lw=0.8)
    ax.grid(True, axis="x", color="#d0d0d0", linewidth=0.6, alpha=0.7)
    ax.set_xlabel("Across-basin median shift across five stochastic realizations")
    ax.set_title("Stochastic realization spread")
    save_figure(fig, figure_path, overwrite)
    plt.close(fig)


def build_cache_row_model_filter() -> list[dict[str, Any]]:
    rows = _read_cache_registry(PREDICTION_CACHE)
    selected = [
        row
        for row in rows
        if str(row["period"]) == "test"
        and str(row["model_name"]) in {POINT_MODEL, QUANTILE_MODEL}
        and str(row["seed"]) == "ensemble"
    ]
    if {row["model_name"] for row in selected} != {POINT_MODEL, QUANTILE_MODEL}:
        raise ValueError("Could not find both ensemble cache rows for activation sensitivity.")
    return selected


def subset_run(run: RunData, basins: set[str]) -> RunData:
    mask = np.asarray([str(value) in basins for value in run.basin_id])
    return replace(
        run,
        y_hat=run.y_hat[mask],
        observed=run.observed[mask],
        basin_id=run.basin_id[mask],
        date=run.date[mask],
    )


def selected_scenarios_q90() -> list[tuple[str, dict[str, Any], list[int]]]:
    config = _load_scenario_config(DEFAULT_SCENARIO_FILE)
    selected = []
    for name in SCENARIOS:
        scenario = dict(config["scenarios"][name])
        if scenario.get("kind") != "original":
            scenario["activation_quantile"] = 0.90
            scenario["saturation_quantile"] = 0.99
        realizations = list(range(1, 6)) if scenario.get("kind") == "stochastic" else [0]
        selected.append((name, scenario, realizations))
    return selected


def threshold_dict_from_existing(basins: set[str]) -> dict[str, dict[str, float]]:
    thresholds = pd.read_csv(FULL_EVAL / "training_thresholds.csv", dtype={"basin_id": str})
    thresholds["basin_id"] = thresholds["basin_id"].astype(str).str.zfill(8)
    period_thresholds = thresholds[thresholds["period"] == "test"].copy()
    if period_thresholds.empty:
        period_thresholds = thresholds.copy()
    thresholds = period_thresholds[period_thresholds["basin_id"].isin(basins)]
    out: dict[str, dict[str, float]] = {}
    for row in thresholds.to_dict("records"):
        out[str(row["basin_id"])] = {
            "q50": float(row["q50"]),
            "q80": float(row["q80"]),
            "q90": float(row["q90"]),
            "q95": float(row["q95"]),
            "q99": float(row["q99"]),
        }
    return out


def pinball_loss(y_hat: np.ndarray, observed: np.ndarray, quantiles: list[float]) -> np.ndarray:
    obs = observed.reshape(-1, 1)
    err = obs - y_hat
    q = np.asarray(quantiles, dtype=np.float64).reshape(1, -1)
    return np.maximum(q * err, (q - 1.0) * err)


def q50_metrics(observed: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    finite = np.isfinite(observed) & np.isfinite(prediction)
    obs = observed[finite]
    pred = prediction[finite]
    if obs.size < 2:
        return {"q50_nse": math.nan, "q50_mae": math.nan}
    residual = pred - obs
    denominator = float(np.sum((obs - np.mean(obs)) ** 2))
    nse = 1.0 - float(np.sum(residual ** 2)) / denominator if denominator > 0 else math.nan
    return {"q50_nse": nse, "q50_mae": float(np.mean(np.abs(residual)))}


def load_event_arrays_for_run(run: RunData) -> dict[str, np.ndarray]:
    if run.observed.size == 1_939_212:
        with np.load(FULL_EVAL / "target_cache" / "test__original__r000.npz", allow_pickle=False) as arrays:
            return {
                "event_positions_flat": np.asarray(arrays["event_positions_flat"], dtype=np.int64),
                "event_offsets": np.asarray(arrays["event_offsets"], dtype=np.int64),
                "event_lengths": np.asarray(arrays["event_lengths"], dtype=np.int64),
                "event_basin_ids": np.asarray(arrays["event_basin_ids"]).astype(str),
                "event_peak_positions": np.asarray(arrays["event_peak_positions"], dtype=np.int64),
            }
    event_arrays = _event_cache_arrays(run, run.observed, "original", 0)
    return {
        "event_positions_flat": event_arrays["event_positions_flat"],
        "event_offsets": event_arrays["event_offsets"],
        "event_lengths": event_arrays["event_lengths"],
        "event_basin_ids": event_arrays["event_basin_ids"].astype(str),
        "event_peak_positions": event_arrays["event_peak_positions"],
    }


def activation_basin_metrics(run: RunData, target: np.ndarray, scenario: str, realization: int) -> pd.DataFrame:
    q50_idx = min(range(len(run.quantiles)), key=lambda idx: abs(float(run.quantiles[idx]) - 0.50))
    rows = []
    basin_ids = np.asarray([str(value) for value in run.basin_id])
    finite_prediction = np.all(np.isfinite(run.y_hat), axis=1)
    for basin in sorted(set(basin_ids)):
        mask = (basin_ids == basin) & finite_prediction & np.isfinite(target)
        obs = target[mask]
        y_hat = run.y_hat[mask]
        row = {
            "period": "test",
            "scenario": scenario,
            "realization": realization,
            "realization_id": realization,
            "run_label": run.run_label,
            "model": run.model,
            "seed": run.seed,
            "basin_id": basin,
            "sample_count": int(obs.size),
        }
        metrics = q50_metrics(obs, y_hat[:, q50_idx] if obs.size else np.asarray([]))
        row.update(metrics)
        if len(run.quantiles) > 1 and obs.size:
            row["mean_pinball"] = float(np.mean(pinball_loss(y_hat, obs, [float(q) for q in run.quantiles])))
        else:
            row["mean_pinball"] = math.nan
        rows.append(row)
    return pd.DataFrame(rows)


def activation_event_metrics(
    run: RunData,
    target: np.ndarray,
    event_arrays: dict[str, np.ndarray],
    scenario: str,
    realization: int,
) -> pd.DataFrame:
    q50_idx = min(range(len(run.quantiles)), key=lambda idx: abs(float(run.quantiles[idx]) - 0.50))
    q95_idx = None
    for idx, quantile in enumerate(run.quantiles):
        if abs(float(quantile) - 0.95) < 1.0e-6:
            q95_idx = idx
            break
    rows = []
    for idx in range(int(event_arrays["event_lengths"].size)):
        offset = int(event_arrays["event_offsets"][idx])
        length = int(event_arrays["event_lengths"][idx])
        positions = event_arrays["event_positions_flat"][offset:offset + length]
        if positions.size == 0:
            continue
        peak_position = int(event_arrays["event_peak_positions"][idx])
        basin = str(event_arrays["event_basin_ids"][idx])
        observed_peak = float(target[peak_position])
        row = {
            "period": "test",
            "scenario": scenario,
            "realization": realization,
            "realization_id": realization,
            "run_label": run.run_label,
            "model": run.model,
            "seed": run.seed,
            "event_id": f"activation_q090_{idx:05d}",
            "basin_id": basin,
            "q50_abs_error_at_peak": float(abs(run.y_hat[peak_position, q50_idx] - observed_peak)),
        }
        if q95_idx is not None:
            event_target = target[positions]
            event_q95 = run.y_hat[positions, q95_idx:q95_idx + 1]
            row["event_pinball_q095"] = float(np.mean(pinball_loss(event_q95, event_target, [0.95])))
        else:
            row["event_pinball_q095"] = math.nan
        rows.append(row)
    return pd.DataFrame(rows)


def activation_eval_once(cache_rows: list[dict[str, Any]], thresholds: dict[str, dict[str, float]], basins: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    runs = {row["model_name"]: subset_run(_load_cached_run(row), basins) for row in cache_rows}
    canonical = runs[POINT_MODEL]
    scenarios = selected_scenarios_q90()
    event_arrays = load_event_arrays_for_run(canonical)
    per_basin_all: list[pd.DataFrame] = []
    event_all: list[pd.DataFrame] = []

    target_by_key: dict[tuple[str, int], np.ndarray] = {("original", 0): np.asarray(canonical.observed, dtype=np.float64)}
    for scenario_name, scenario, realizations in scenarios:
        for realization in realizations:
            target, _, _ = _apply_scenario(canonical, thresholds, scenario_name, scenario, realization, set())
            target_by_key[(scenario_name, realization)] = target

    for model_name, run in runs.items():
        for (scenario_name, realization), target in target_by_key.items():
            per_basin_all.append(activation_basin_metrics(run, target, scenario_name, realization))
            event_all.append(activation_event_metrics(run, target, event_arrays, scenario_name, realization))
    per_basin_df = pd.concat(per_basin_all, ignore_index=True)
    event_df = pd.concat(event_all, ignore_index=True)
    per_basin_delta = add_delta_columns(per_basin_df, ["q50_nse", "q50_mae", "mean_pinball"], ["period", "run_label", "model", "basin_id"])
    event_delta = add_delta_columns(event_df, ["q50_abs_error_at_peak", "event_pinball_q095"], ["period", "run_label", "model", "event_id", "basin_id"])
    return per_basin_delta, event_delta


def add_delta_columns(df: pd.DataFrame, metrics: list[str], keys: list[str]) -> pd.DataFrame:
    original = df[df["scenario"] == "original"][keys + metrics].copy()
    original = original.rename(columns={metric: f"{metric}_original" for metric in metrics})
    perturbed = df[df["scenario"] != "original"].copy()
    merged = perturbed.merge(original, on=keys, how="left")
    for metric in metrics:
        merged[f"{metric}_delta_from_original"] = pd.to_numeric(merged[metric], errors="coerce") - pd.to_numeric(merged[f"{metric}_original"], errors="coerce")
    return merged


def activation_summary_from_deltas(per_basin: pd.DataFrame, event: pd.DataFrame) -> pd.DataFrame:
    aggregate_pop = collapse_aggregate_population(per_basin)
    event_pop = collapse_event_population(event)
    pop = pd.concat([aggregate_pop, event_pop], ignore_index=True)
    rows = []
    for keys, group in pop.groupby(["model", "metric_key", "scenario"], dropna=False):
        model, metric, scenario = keys
        values = finite_series(group["value"])
        rows.append(
            {
                "activation_quantile": "q0.90",
                "model": model,
                "metric": metric,
                "scenario": scenario,
                "median_shift": float(values.median()) if len(values) else math.nan,
                "n_basins": int(group["basin_id"].nunique()),
            }
        )
    return pd.DataFrame(rows), pop


def run_activation_sensitivity(
    analysis_dir: Path,
    q80_population: pd.DataFrame,
    overwrite: bool,
    full_runtime_limit_seconds: float,
) -> tuple[pd.DataFrame, str]:
    activation_dir = analysis_dir / "activation_q090"
    activation_dir.mkdir(parents=True, exist_ok=True)
    cache_rows = build_cache_row_model_filter()
    canonical = _load_cached_run([row for row in cache_rows if row["model_name"] == POINT_MODEL][0])
    all_basins = sorted(set(str(value) for value in canonical.basin_id))
    pilot_basins = set(all_basins[:10])
    pilot_basin_file = activation_dir / "pilot_10_basin_list.txt"
    pilot_basin_file.write_text("\n".join(sorted(pilot_basins)) + "\n", encoding="utf-8")
    thresholds = threshold_dict_from_existing(pilot_basins)
    pilot_start = perf_counter()
    pilot_per_basin, pilot_event = activation_eval_once(cache_rows, thresholds, pilot_basins)
    pilot_seconds = perf_counter() - pilot_start
    estimated_full_seconds = pilot_seconds * (len(all_basins) / len(pilot_basins))

    status = "pilot_only"
    full_pop = pd.DataFrame()
    q90_summary = pd.DataFrame()
    full_seconds = math.nan
    if estimated_full_seconds <= full_runtime_limit_seconds:
        full_basin_file = activation_dir / "full_531_basin_list.txt"
        full_basin_file.write_text("\n".join(all_basins) + "\n", encoding="utf-8")
        thresholds = threshold_dict_from_existing(set(all_basins))
        full_start = perf_counter()
        full_per_basin, full_event = activation_eval_once(cache_rows, thresholds, set(all_basins))
        full_seconds = perf_counter() - full_start
        q90_summary, full_pop = activation_summary_from_deltas(full_per_basin, full_event)
        status = "full_completed"
    else:
        q90_summary, full_pop = activation_summary_from_deltas(pilot_per_basin, pilot_event)

    q80_summary = (
        q80_population.groupby(["model", "metric_key", "scenario"], dropna=False)["value"]
        .median()
        .reset_index(name="q080_median_shift")
    )
    compare = q90_summary.merge(
        q80_summary,
        left_on=["model", "metric", "scenario"],
        right_on=["model", "metric_key", "scenario"],
        how="left",
    )
    compare = compare.drop(columns=["metric_key"], errors="ignore")
    compare["q090_minus_q080_median_shift"] = compare["median_shift"] - compare["q080_median_shift"]
    corr_rows = []
    if status == "full_completed":
        q80_for_corr = q80_population[["model", "metric_key", "scenario", "basin_id", "value"]].rename(
            columns={"metric_key": "metric", "value": "q080_value"}
        )
        q90_for_corr = full_pop.rename(columns={"value": "q090_value"})
        merged = q80_for_corr.merge(
            q90_for_corr[["model", "metric_key", "scenario", "basin_id", "q090_value"]].rename(columns={"metric_key": "metric"}),
            on=["model", "metric", "scenario", "basin_id"],
            how="inner",
        )
        for keys, group in merged.groupby(["model", "metric", "scenario"], dropna=False):
            model, metric, scenario = keys
            corr_rows.append(
                {
                    "model": model,
                    "metric": metric,
                    "scenario": scenario,
                    "basin_level_spearman_q080_q090": spearman_corr(group["q080_value"], group["q090_value"]),
                }
            )
    corr_df = pd.DataFrame(corr_rows)
    if not corr_df.empty:
        compare = compare.merge(corr_df, on=["model", "metric", "scenario"], how="left")
    compare["pilot_seconds_10_basins"] = pilot_seconds
    compare["estimated_full_seconds"] = estimated_full_seconds
    compare["full_seconds"] = full_seconds
    compare["status"] = status
    compare["activation_q090_command"] = (
        r"R:\Code\Envs\nh_quantum\python.exe experiments\rating_curve_uncertainty\run_major_review_statistical_qc.py --overwrite"
    )

    write_df(activation_dir / "activation_threshold_sensitivity.csv", compare, overwrite, [analysis_dir])
    report_lines = [
        "# Activation Threshold Sensitivity",
        "",
        f"- Pilot: 10 basins, {pilot_seconds:.2f} seconds.",
        f"- Estimated full runtime: {estimated_full_seconds:.2f} seconds ({estimated_full_seconds / 3600:.2f} hours).",
        f"- Status: {status}.",
    ]
    if status == "full_completed":
        report_lines.append(f"- Full run completed in {full_seconds:.2f} seconds.")
    else:
        report_lines.append("- Full run was not launched because estimated runtime exceeded the configured two-hour threshold.")
    report_lines.append("- Q0.90 activation used Q0.99 saturation, existing deterministic multipliers, existing stochastic seeds, fixed cached predictions, and the same Q0.99 event evaluation definition.")
    write_text(activation_dir / "activation_threshold_sensitivity_report.md", "\n".join(report_lines) + "\n", overwrite, [analysis_dir])
    return compare, "\n".join(report_lines) + "\n"


def create_figures(population: pd.DataFrame, regional: pd.DataFrame, stochastic: pd.DataFrame, figure_dir: Path, overwrite: bool) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    plot_model_cdfs(
        population,
        "q50_nse",
        [POINT_MODEL, QUANTILE_MODEL],
        "Aggregate NSE shift by model",
        "NSE shift",
        (-0.30, 0.12),
        figure_dir / "aggregate_nse_shift_by_model",
        overwrite,
    )
    plot_model_cdfs(
        population,
        "mean_pinball",
        [QUANTILE_MODEL],
        "Quantile LSTM mean-pinball shift",
        "Mean pinball shift (mm d$^{-1}$)",
        (-0.08, 0.30),
        figure_dir / "aggregate_mean_pinball_shift_quantile",
        overwrite,
    )
    plot_model_cdfs(
        population,
        "peak_q50_error",
        [POINT_MODEL, QUANTILE_MODEL],
        "Event peak-error shift by model",
        "Peak error shift (mm d$^{-1}$)",
        (-20.0, 42.0),
        figure_dir / "event_peak_error_shift_by_model",
        overwrite,
    )
    plot_model_cdfs(
        population,
        "event_pinball_q095",
        [QUANTILE_MODEL],
        "Quantile LSTM q0.95 event-pinball shift",
        "q0.95 event pinball shift (mm d$^{-1}$)",
        (-8.0, 25.0),
        figure_dir / "event_q095_pinball_shift_quantile",
        overwrite,
    )
    plot_regional_normalization(regional, figure_dir / "regional_normalization_sensitivity", overwrite)
    plot_stochastic_spread(stochastic, figure_dir / "stochastic_realization_spread", overwrite)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", type=Path, default=DEFAULT_ANALYSIS_DIR)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURE_DIR)
    parser.add_argument("--overwrite", action="store_true", help="Overwrite only this runner's staged output files.")
    parser.add_argument("--bootstrap-replicates", type=int, default=BOOTSTRAP_REPLICATES)
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    parser.add_argument("--activation-runtime-limit-seconds", type=float, default=7200.0)
    args = parser.parse_args()

    analysis_dir = args.analysis_dir
    figure_dir = args.figure_dir
    allowed_roots = [analysis_dir, figure_dir]
    planned = [analysis_dir / name for name in ANALYSIS_OUTPUTS]
    planned.extend([analysis_dir / "activation_q090" / name for name in ACTIVATION_OUTPUTS])
    planned.extend([figure_dir / name for name in FIGURE_OUTPUTS])
    check_outputs(planned, args.overwrite)

    per_basin_cols = [
        "period",
        "scenario",
        "realization",
        "model",
        "basin_id",
        "q50_nse_delta_from_original",
        "q50_mae_delta_from_original",
        "mean_pinball_delta_from_original",
    ]
    event_cols = [
        "period",
        "scenario",
        "realization",
        "model",
        "event_id",
        "basin_id",
        "threshold_value",
        "observed_peak",
        "q50_abs_error_at_peak",
        "q50_abs_error_at_peak_original",
        "q50_abs_error_at_peak_delta_from_original",
        "event_pinball_q095_delta_from_original",
    ]
    per_basin = pd.read_csv(FULL_EVAL / "per_basin_metric_sensitivity.csv", usecols=per_basin_cols, dtype={"basin_id": str})
    event = pd.read_csv(FULL_EVAL / "event_metric_sensitivity.csv", usecols=event_cols, dtype={"basin_id": str})
    per_basin["basin_id"] = per_basin["basin_id"].astype(str).str.zfill(8)
    event["basin_id"] = event["basin_id"].astype(str).str.zfill(8)
    validate_source_values(per_basin, event)

    aggregate_pop = collapse_aggregate_population(per_basin)
    event_pop = collapse_event_population(event)
    population = pd.concat([aggregate_pop, event_pop], ignore_index=True)
    denominator = int(population[(population["metric_key"] == "mean_pinball") & (population["model"] == QUANTILE_MODEL)]["value"].notna().sum())
    if denominator != 2655:
        raise AssertionError(f"Mean-pinball denominator expected 2655 finite rows, got {denominator}.")
    if population[(population["model"] == POINT_MODEL) & (population["prediction_label"].str.contains("q0.50", na=False))].shape[0]:
        raise AssertionError("Deterministic point predictions were labeled q0.50.")

    metric_summary = summarize_population(aggregate_pop, "basin-cluster median over basin-model-scenario rows")
    event_summary = summarize_population(event_pop, "event rows averaged within basin-realization, then basin-cluster median")
    main_pop = population[population["required_panel"]].copy()
    bootstrap_main = bootstrap_medians(main_pop, seed=args.bootstrap_seed, replicates=args.bootstrap_replicates, aggregation="basin-cluster bootstrap; paired basin samples across scenarios")
    bootstrap_model = bootstrap_medians(population, seed=args.bootstrap_seed, replicates=args.bootstrap_replicates, aggregation="basin-cluster bootstrap; paired basin samples across scenarios")
    stochastic_spread, stochastic_assessment = stochastic_realization_spread(per_basin, event)
    crossing, crossing_report = quantile_crossing_audit()
    perturb_qc_df, perturb_mono_df, perturb_report = perturbation_qc()
    regional, regional_rank, regional_report = regional_normalization(event)
    bootstrap_region = bootstrap_regional_medians(regional, seed=args.bootstrap_seed, replicates=args.bootstrap_replicates)
    bootstrap_spear = bootstrap_spearman(regional, seed=args.bootstrap_seed, replicates=args.bootstrap_replicates)

    analysis_dir.mkdir(parents=True, exist_ok=True)
    write_df(analysis_dir / "model_specific_metric_summary.csv", metric_summary, args.overwrite, allowed_roots)
    write_df(analysis_dir / "model_specific_cdf_population.csv", population, args.overwrite, allowed_roots)
    write_df(analysis_dir / "model_specific_event_summary.csv", event_summary, args.overwrite, allowed_roots)
    write_df(analysis_dir / "bootstrap_main_metric_shifts.csv", bootstrap_main, args.overwrite, allowed_roots)
    write_df(analysis_dir / "bootstrap_model_specific_shifts.csv", bootstrap_model, args.overwrite, allowed_roots)
    write_df(analysis_dir / "bootstrap_regional_medians.csv", bootstrap_region, args.overwrite, allowed_roots)
    write_df(analysis_dir / "bootstrap_spearman_correlations.csv", bootstrap_spear, args.overwrite, allowed_roots)
    write_df(analysis_dir / "stochastic_realization_spread.csv", stochastic_spread, args.overwrite, allowed_roots)
    write_text(analysis_dir / "stochastic_realization_assessment.md", stochastic_assessment, args.overwrite, allowed_roots)
    write_df(analysis_dir / "quantile_crossing_audit.csv", crossing, args.overwrite, allowed_roots)
    write_text(analysis_dir / "quantile_crossing_report.md", crossing_report, args.overwrite, allowed_roots)
    write_df(analysis_dir / "perturbation_qc.csv", perturb_qc_df, args.overwrite, allowed_roots)
    write_df(analysis_dir / "perturbation_monotonicity_audit.csv", perturb_mono_df, args.overwrite, allowed_roots)
    write_text(analysis_dir / "perturbation_qc_report.md", perturb_report, args.overwrite, allowed_roots)
    write_df(analysis_dir / "regional_normalization_sensitivity.csv", regional, args.overwrite, allowed_roots)
    write_df(analysis_dir / "regional_normalization_rank_summary.csv", regional_rank, args.overwrite, allowed_roots)
    write_text(analysis_dir / "regional_normalization_report.md", regional_report, args.overwrite, allowed_roots)

    activation_compare, _ = run_activation_sensitivity(
        analysis_dir,
        population,
        args.overwrite,
        args.activation_runtime_limit_seconds,
    )
    create_figures(population, regional, stochastic_spread, figure_dir, args.overwrite)

    figure_paths = [figure_dir / name for name in FIGURE_OUTPUTS]
    empty = [path for path in figure_paths if not path.exists() or path.stat().st_size <= 0]
    if empty:
        raise RuntimeError("Missing or empty staged figures: " + ", ".join(rel(path) for path in empty))

    print(f"wrote analysis outputs to {analysis_dir}")
    print(f"wrote figures to {figure_dir}")
    print(f"mean-pinball finite denominator={denominator}")
    print(f"activation status={activation_compare['status'].iloc[0] if not activation_compare.empty else 'unknown'}")


if __name__ == "__main__":
    main()
