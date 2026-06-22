"""Forensic audit of rating-curve manuscript estimands and provenance.

This script is intentionally read-only with respect to existing analysis
artifacts. It writes a new isolated audit bundle under
experiments/results/rating_curve_uncertainty/major_review_qc/audit and refuses
to overwrite any requested output file.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ruamel.yaml import YAML


REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "experiments" / "results" / "rating_curve_uncertainty"
FULL_EVAL = RESULTS_ROOT / "full_eval_ensemble"
DMG_EVAL = RESULTS_ROOT / "full_eval_dmg_aligned_epoch20"
FIGURE_QC = RESULTS_ROOT / "manuscript_figure_qc"
PREDICTION_CACHE = RESULTS_ROOT / "prediction_cache"
MANUSCRIPT_ROOT = Path(r"R:\Code\manuscripts\rating-curve-target-sensitivity-manuscript-pro")
OUT_DIR = RESULTS_ROOT / "major_review_qc" / "audit"

POINT_MODEL = "standard_cudalstm_ensemble"
QUANTILE_MODEL = "classicallstm_ensemble"
MODEL_ORDER = [POINT_MODEL, QUANTILE_MODEL]
SCENARIOS = [
    "tail_flatten_20",
    "tail_amplify_20",
    "tail_amplify_50",
    "tail_stochastic_moderate",
    "tail_stochastic_strong",
]
DETERMINISTIC_SCENARIOS = {"tail_flatten_20", "tail_amplify_20", "tail_amplify_50"}
STOCHASTIC_SCENARIOS = {"tail_stochastic_moderate", "tail_stochastic_strong"}

OUTPUT_NAMES = [
    "estimand_population_audit.csv",
    "figure_population_trace.csv",
    "event_definition_audit.md",
    "perturbation_reproducibility_audit.md",
    "perturbation_parameter_inventory.csv",
    "model_configuration_inventory.csv",
    "quantile_crossing_input_inventory.md",
    "audit_summary.md",
]


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


def read_csv(path: Path, **kwargs: Any) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, **kwargs)


def finite_count(values: pd.Series) -> int:
    numeric = pd.to_numeric(values, errors="coerce")
    return int(np.isfinite(numeric.to_numpy(dtype=float)).sum())


def nonfinite_count(values: pd.Series) -> int:
    numeric = pd.to_numeric(values, errors="coerce")
    return int((~np.isfinite(numeric.to_numpy(dtype=float))).sum())


def join_unique(values: Any) -> str:
    if isinstance(values, pd.Series):
        seq = values.dropna().astype(str).tolist()
    else:
        seq = [str(value) for value in values if value is not None and not pd.isna(value)]
    return ";".join(sorted(dict.fromkeys(seq)))


def scalar(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    if isinstance(value, (list, tuple)):
        return ";".join(str(item) for item in value)
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True)
    return str(value)


def load_axis_ranges() -> dict[tuple[str, str], dict[str, Any]]:
    path = FIGURE_QC / "figure_axis_audit.csv"
    axis = read_csv(path)
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for row in axis.to_dict("records"):
        out[(str(row["figure"]), str(row["panel"]))] = row
    return out


def collapse_per_basin(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    grouped = (
        df.groupby(["scenario", "model", "basin_id"], dropna=False)[value_col]
        .median()
        .reset_index()
    )
    return grouped


def collapse_events_to_basin(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    basin_realization = (
        df.groupby(["scenario", "model", "realization", "basin_id"], dropna=False)[value_col]
        .mean()
        .reset_index()
    )
    return (
        basin_realization.groupby(["scenario", "model", "basin_id"], dropna=False)[value_col]
        .median()
        .reset_index()
    )


def build_figure_population_trace() -> tuple[pd.DataFrame, dict[str, Any]]:
    axis_ranges = load_axis_ranges()
    per_basin_cols = [
        "period",
        "scenario",
        "realization",
        "model",
        "basin_id",
        "q50_nse_delta_from_original",
        "mean_pinball_delta_from_original",
    ]
    event_cols = [
        "period",
        "scenario",
        "realization",
        "model",
        "basin_id",
        "event_id",
        "q50_abs_error_at_peak_delta_from_original",
        "event_pinball_q095_delta_from_original",
    ]
    per_basin = read_csv(FULL_EVAL / "per_basin_metric_sensitivity.csv", usecols=per_basin_cols)
    events = read_csv(FULL_EVAL / "event_metric_sensitivity.csv", usecols=event_cols)

    panels = [
        {
            "figure": "Figure 3",
            "panel": "A",
            "metric": "q50_nse_delta_from_original",
            "source": FULL_EVAL / "per_basin_metric_sensitivity.csv",
            "kind": "per_basin",
            "current_models": {POINT_MODEL, QUANTILE_MODEL},
            "correct_models": {POINT_MODEL, QUANTILE_MODEL},
            "row_definition": "one basin-model-scenario value; stochastic realizations collapsed by basin-model median",
        },
        {
            "figure": "Figure 3",
            "panel": "B",
            "metric": "mean_pinball_delta_from_original",
            "source": FULL_EVAL / "per_basin_metric_sensitivity.csv",
            "kind": "per_basin",
            "current_models": {POINT_MODEL, QUANTILE_MODEL},
            "correct_models": {QUANTILE_MODEL},
            "row_definition": "one basin-model-scenario value; stochastic realizations collapsed by basin-model median",
        },
        {
            "figure": "Figure 4",
            "panel": "A",
            "metric": "q50_abs_error_at_peak_delta_from_original",
            "source": FULL_EVAL / "event_metric_sensitivity.csv",
            "kind": "event",
            "current_models": {POINT_MODEL, QUANTILE_MODEL},
            "correct_models": {POINT_MODEL, QUANTILE_MODEL},
            "row_definition": "one basin-model-scenario value after within-basin event averaging; stochastic realizations collapsed by basin-model median",
        },
        {
            "figure": "Figure 4",
            "panel": "B",
            "metric": "event_pinball_q095_delta_from_original",
            "source": FULL_EVAL / "event_metric_sensitivity.csv",
            "kind": "event",
            "current_models": {QUANTILE_MODEL},
            "correct_models": {QUANTILE_MODEL},
            "row_definition": "one basin-model-scenario value after within-basin event averaging; stochastic realizations collapsed by basin-model median",
        },
    ]

    rows: list[dict[str, Any]] = []
    panel_totals: dict[str, Any] = {}
    for panel in panels:
        metric = str(panel["metric"])
        figure = str(panel["figure"])
        letter = str(panel["panel"])
        axis = axis_ranges[(figure, letter)]
        source_df = per_basin if panel["kind"] == "per_basin" else events
        source_df = source_df[
            (source_df["period"] == "test") & source_df["scenario"].isin(SCENARIOS)
        ].copy()
        source_df[metric] = pd.to_numeric(source_df[metric], errors="coerce")
        collapsed = (
            collapse_per_basin(source_df, metric)
            if panel["kind"] == "per_basin"
            else collapse_events_to_basin(source_df, metric)
        )
        current_values = collapsed[collapsed["model"].isin(panel["current_models"])][metric]
        correct_values = collapsed[collapsed["model"].isin(panel["correct_models"])][metric]
        panel_key = f"{figure} {letter}"
        panel_totals[panel_key] = {
            "current_total": int(axis["n_total"]),
            "current_clipped": int(axis["n_clipped"]),
            "computed_current_finite": finite_count(current_values),
            "computed_correct_finite": finite_count(correct_values),
            "correct_model_filter": join_unique(panel["correct_models"]),
            "current_model_filter": join_unique(panel["current_models"]),
        }
        for model in MODEL_ORDER:
            for scenario in SCENARIOS:
                raw = source_df[
                    (source_df["model"] == model) & (source_df["scenario"] == scenario)
                ]
                collapsed_subset = collapsed[
                    (collapsed["model"] == model) & (collapsed["scenario"] == scenario)
                ]
                values = pd.to_numeric(collapsed_subset[metric], errors="coerce")
                finite = values[np.isfinite(values)]
                lo = float(axis["chosen_min"])
                hi = float(axis["chosen_max"])
                n_below = int((finite < lo).sum())
                n_above = int((finite > hi).sum())
                current_included = model in panel["current_models"]
                correct_included = model in panel["correct_models"]
                rows.append(
                    {
                        "figure": figure,
                        "panel": letter,
                        "metric": metric,
                        "source_path": rel(Path(panel["source"])),
                        "model": model,
                        "scenario": scenario,
                        "current_panel_includes_model": current_included,
                        "scientifically_expected_includes_model": correct_included,
                        "row_definition": panel["row_definition"],
                        "raw_rows_before_finite_filter": int(len(raw)),
                        "raw_finite_rows": finite_count(raw[metric]) if metric in raw else 0,
                        "raw_realizations": join_unique(raw["realization"]) if not raw.empty else "",
                        "raw_realization_count": int(raw["realization"].nunique()) if not raw.empty else 0,
                        "raw_basin_count": int(raw["basin_id"].nunique()) if not raw.empty else 0,
                        "raw_event_count": int(raw["event_id"].nunique()) if "event_id" in raw else "",
                        "display_rows_after_aggregation": int(len(collapsed_subset)),
                        "display_finite_rows": int(len(finite)),
                        "display_nonfinite_rows": int(len(values) - len(finite)),
                        "display_min": float(finite.min()) if len(finite) else math.nan,
                        "display_max": float(finite.max()) if len(finite) else math.nan,
                        "display_range_min": lo,
                        "display_range_max": hi,
                        "rows_below_display_range": n_below,
                        "rows_above_display_range": n_above,
                        "total_clipped": n_below + n_above,
                        "clipped_fraction": (n_below + n_above) / len(finite) if len(finite) else math.nan,
                        "panel_annotation_total": int(axis["n_total"]) if current_included else "",
                        "panel_annotation_clipped": int(axis["n_clipped"]) if current_included else "",
                        "model_filter_issue": (
                            "inappropriate deterministic mean-pinball rows included"
                            if figure == "Figure 3" and letter == "B" and model == POINT_MODEL
                            else ""
                        ),
                    }
                )
    return pd.DataFrame(rows), panel_totals


def scenario_realization_text(df: pd.DataFrame) -> str:
    counts = df.groupby("scenario")["realization"].nunique().to_dict()
    parts = [f"{scenario}={int(counts.get(scenario, 0))}" for scenario in SCENARIOS]
    return "; ".join(parts)


def expected_row_text(model_count: int, quantile_only: bool = False) -> str:
    rows = model_count * (len(DETERMINISTIC_SCENARIOS) * 1 + len(STOCHASTIC_SCENARIOS) * 5)
    label = "13" if quantile_only else str(rows)
    return label


def estimand_row(
    manuscript_object: str,
    panel_or_row: str,
    metric: str,
    source_path: Path,
    source_columns: list[str],
    df: pd.DataFrame,
    value_col: str,
    prediction_type: str,
    one_row_represents: str,
    notes: str,
    defensible: str,
    expected_models: int,
    expected_rows: str,
    model_filter: str = "stored summary filter",
) -> dict[str, Any]:
    subset = df[(df["period"] == "test") & (df["scenario"].isin(SCENARIOS)) & (df["metric"] == metric)]
    if "threshold_type" in subset:
        subset = subset[subset["threshold_type"].fillna("basin_p99").eq("basin_p99")]
    models = join_unique(subset["model"]) if "model" in subset else ""
    prediction = prediction_type
    model_pooling = (
        "pooled deterministic point-prediction ensemble and quantile LSTM ensemble"
        if {POINT_MODEL, QUANTILE_MODEL}.issubset(set(subset.get("model", pd.Series(dtype=str)).dropna().astype(str)))
        else "quantile LSTM only"
        if models == QUANTILE_MODEL
        else "single model or unavailable"
    )
    return {
        "manuscript_object": manuscript_object,
        "panel_or_row": panel_or_row,
        "metric": metric,
        "source_path": rel(source_path),
        "source_columns": ";".join(source_columns),
        "period": "test",
        "model_filter": model_filter,
        "models_included": models,
        "prediction_type": prediction,
        "scenario_filter": ";".join(SCENARIOS),
        "deterministic_or_stochastic": "deterministic scenarios use one target realization; stochastic scenarios use five target realizations",
        "seed_handling": "seed-level predictions were pre-ensembled; rows use seed=ensemble",
        "realization_handling": scenario_realization_text(subset) if "realization" in subset else "",
        "event_handling": "not event-conditioned" if "event" not in metric and "peak" not in metric else "Q0.99 event-conditioned summary over fixed event masks",
        "basin_handling": "whole-period aggregate row" if "basin" not in source_path.name else "basin-level source rows",
        "one_row_represents": one_row_represents,
        "n_basins_expected": 531,
        "n_models_expected": expected_models,
        "n_scenarios_expected": 5,
        "n_realizations_expected": "deterministic=1; stochastic=5",
        "n_rows_expected": expected_rows,
        "n_rows_actual": int(len(subset)),
        "n_missing": int(pd.to_numeric(subset[value_col], errors="coerce").isna().sum()) if value_col in subset else "",
        "n_nonfinite": nonfinite_count(subset[value_col]) if value_col in subset else "",
        "model_pooling": model_pooling,
        "pooling_scientifically_defensible": defensible,
        "notes": notes,
    }


def figure_estimand_row(
    trace: pd.DataFrame,
    manuscript_object: str,
    panel: str,
    metric: str,
    source_path: Path,
    prediction_type: str,
    defensible: str,
    notes: str,
    expected_models: int,
    expected_rows: int,
    model_filter: str,
) -> dict[str, Any]:
    subset = trace[(trace["figure"] == manuscript_object) & (trace["panel"] == panel)]
    included = subset[subset["current_panel_includes_model"] == True]  # noqa: E712
    return {
        "manuscript_object": manuscript_object,
        "panel_or_row": panel,
        "metric": metric,
        "source_path": rel(source_path),
        "source_columns": "period;scenario;realization;model;basin_id;metric_delta",
        "period": "test",
        "model_filter": model_filter,
        "models_included": join_unique(included["model"]),
        "prediction_type": prediction_type,
        "scenario_filter": ";".join(SCENARIOS),
        "deterministic_or_stochastic": "deterministic scenarios have one realization; stochastic scenarios collapsed across five realizations",
        "seed_handling": "seed-level predictions were pre-ensembled; rows use seed=ensemble",
        "realization_handling": "stochastic target realizations collapsed by basin-model median",
        "event_handling": "within-basin event averaging before realization collapse" if "Figure 4" in manuscript_object else "not event-conditioned",
        "basin_handling": "one displayed row per basin-model-scenario",
        "one_row_represents": join_unique(included["row_definition"]),
        "n_basins_expected": 531,
        "n_models_expected": expected_models,
        "n_scenarios_expected": 5,
        "n_realizations_expected": "deterministic=1; stochastic=5 collapsed to one",
        "n_rows_expected": expected_rows,
        "n_rows_actual": int(included["display_finite_rows"].sum()),
        "n_missing": int(included["display_nonfinite_rows"].sum()),
        "n_nonfinite": int(included["display_nonfinite_rows"].sum()),
        "model_pooling": (
            "pooled deterministic point-prediction ensemble and quantile LSTM ensemble"
            if expected_models == 2
            else "quantile LSTM only"
        ),
        "pooling_scientifically_defensible": defensible,
        "notes": notes,
    }


def build_estimand_population_audit(trace: pd.DataFrame) -> pd.DataFrame:
    metric_deltas = read_csv(FULL_EVAL / "metric_sensitivity_deltas.csv")
    event_deltas = read_csv(FULL_EVAL / "event_sensitivity_deltas.csv")
    rows: list[dict[str, Any]] = []
    metric_source_cols = [
        "period",
        "run_label",
        "scenario",
        "realization",
        "model",
        "seed",
        "metric",
        "original",
        "perturbed",
        "delta",
    ]
    event_source_cols = metric_source_cols + ["threshold_type"]
    summary_unit = "one model-realization whole-period delta; deterministic scenarios have one target realization, stochastic scenarios have five"
    rows.append(
        estimand_row(
            "Table 3 / Figure 5",
            "q0.50 NSE",
            "q50_nse",
            FULL_EVAL / "metric_sensitivity_deltas.csv",
            metric_source_cols,
            metric_deltas,
            "delta",
            "central prediction: deterministic point prediction plus quantile q0.50",
            summary_unit,
            "Table value is median_delta from metric_sensitivity_summary.csv after grouping only by period/scenario/metric.",
            "conditional: only defensible if explicitly labeled as pooled central-prediction ensembles",
            2,
            expected_row_text(2),
        )
    )
    rows.append(
        estimand_row(
            "Table 3 / Figure 5",
            "q0.50 MAE",
            "q50_mae",
            FULL_EVAL / "metric_sensitivity_deltas.csv",
            metric_source_cols,
            metric_deltas,
            "delta",
            "central prediction: deterministic point prediction plus quantile q0.50",
            summary_unit,
            "Current Table 3 medians are not deterministic-only or quantile-only; they are medians over model-realization deltas.",
            "conditional: only defensible if explicitly labeled as pooled central-prediction ensembles",
            2,
            expected_row_text(2),
        )
    )
    rows.append(
        estimand_row(
            "Table 3 / Figure 5",
            "Mean pinball",
            "mean_pinball",
            FULL_EVAL / "metric_sensitivity_deltas.csv",
            metric_source_cols,
            metric_deltas,
            "delta",
            "mixed: deterministic q0.50-only pinball surrogate plus quantile five-quantile mean pinball",
            summary_unit,
            "Deterministic rows are finite because the evaluator computes pinball for any available quantile set, including q0.50 only.",
            "no: the deterministic q0.50-only surrogate is not the same estimand as five-quantile mean pinball",
            2,
            expected_row_text(2),
        )
    )
    rows.append(
        estimand_row(
            "Table 3 / Figure 5",
            "q0.95 upper miss rate",
            "q95_upper_miss_rate",
            FULL_EVAL / "metric_sensitivity_deltas.csv",
            metric_source_cols,
            metric_deltas,
            "delta",
            "quantile LSTM q0.95 only",
            summary_unit,
            "Deterministic rows are absent from this metric because q0.95 is unavailable.",
            "yes",
            1,
            expected_row_text(1, quantile_only=True),
        )
    )
    rows.append(
        estimand_row(
            "Table 3 / Figure 5",
            "q0.95 event pinball",
            "event_pinball_q095_mean",
            FULL_EVAL / "event_sensitivity_deltas.csv",
            event_source_cols,
            event_deltas,
            "delta",
            "quantile LSTM q0.95 only",
            "one model-realization event-summary delta over fixed Q0.99 events",
            "Event masks and peak days come from target_cache event arrays derived from original observations.",
            "yes",
            1,
            expected_row_text(1, quantile_only=True),
        )
    )
    rows.append(
        estimand_row(
            "Table 3 / Figure 5",
            "Peak q0.50 error",
            "q50_abs_error_at_peak_mean",
            FULL_EVAL / "event_sensitivity_deltas.csv",
            event_source_cols,
            event_deltas,
            "delta",
            "central prediction: deterministic point prediction plus quantile q0.50",
            "one model-realization event-summary delta over fixed Q0.99 events",
            "Current medians pool the deterministic central prediction and the quantile q0.50 prediction.",
            "conditional: only defensible if explicitly labeled as pooled central-prediction ensembles",
            2,
            expected_row_text(2),
        )
    )
    rows.extend(
        [
            figure_estimand_row(
                trace,
                "Figure 3",
                "A",
                "q50_nse_delta_from_original",
                FULL_EVAL / "per_basin_metric_sensitivity.csv",
                "central prediction: deterministic point prediction plus quantile q0.50",
                "conditional: pooled central-prediction CDF if labeled that way",
                "Current displayed CDF denominator is 5310 = 531 basins x 5 scenarios x 2 models.",
                2,
                5310,
                "POINT_MODEL and QUANTILE_MODEL",
            ),
            figure_estimand_row(
                trace,
                "Figure 3",
                "B",
                "mean_pinball_delta_from_original",
                FULL_EVAL / "per_basin_metric_sensitivity.csv",
                "mixed deterministic q0.50-only pinball plus quantile five-quantile mean pinball",
                "no",
                "This is the denominator defect: the current model filter includes deterministic rows; quantile-only expected denominator is 2655.",
                2,
                5310,
                "BUG: POINT_MODEL and QUANTILE_MODEL; expected QUANTILE_MODEL only",
            ),
            figure_estimand_row(
                trace,
                "Figure 4",
                "A",
                "q50_abs_error_at_peak_delta_from_original",
                FULL_EVAL / "event_metric_sensitivity.csv",
                "central prediction: deterministic point prediction plus quantile q0.50",
                "conditional: pooled central-prediction CDF if labeled that way",
                "Current displayed CDF denominator is 5310 after within-basin event averaging and stochastic median collapse.",
                2,
                5310,
                "POINT_MODEL and QUANTILE_MODEL",
            ),
            figure_estimand_row(
                trace,
                "Figure 4",
                "B",
                "event_pinball_q095_delta_from_original",
                FULL_EVAL / "event_metric_sensitivity.csv",
                "quantile LSTM q0.95 only",
                "yes",
                "Current displayed CDF denominator is 2655 = 531 basins x 5 scenarios x quantile model.",
                1,
                2655,
                "QUANTILE_MODEL only",
            ),
        ]
    )
    return pd.DataFrame(rows)


def yaml_load(path: Path) -> Any:
    yaml = YAML(typ="safe")
    with path.open("r", encoding="utf-8") as handle:
        return yaml.load(handle)


def build_perturbation_parameter_inventory() -> pd.DataFrame:
    scenarios_path = REPO_ROOT / "experiments" / "rating_curve_uncertainty" / "perturbation_scenarios.yml"
    cfg = yaml_load(scenarios_path)
    job = read_csv(FULL_EVAL / "job_registry.csv")
    realized_col = "realization" if "realization" in job.columns else "realization_id"
    realized = (
        job[(job["period"] == "test") & (job["scenario"].isin(SCENARIOS))]
        .groupby("scenario")[realized_col]
        .nunique()
        .to_dict()
    )
    rows: list[dict[str, Any]] = []
    eps = cfg.get("eps", "")
    scenario_items = cfg.get("scenarios", {})
    if isinstance(scenario_items, dict):
        iterator = scenario_items.items()
    else:
        iterator = ((scenario.get("name", ""), scenario) for scenario in scenario_items)
    for name, scenario in iterator:
        if name not in SCENARIOS:
            continue
        kind = scenario.get("kind", scenario.get("type", ""))
        stochastic = kind == "stochastic"
        rows.append(
            {
                "scenario": name,
                "type": kind,
                "eps": eps,
                "activation_quantile": scenario.get("activation_quantile", cfg.get("default_activation_quantile", "")),
                "saturation_quantile": scenario.get("saturation_quantile", cfg.get("default_saturation_quantile", "")),
                "event_threshold_quantile": scenario.get("event_threshold_quantile", cfg.get("default_event_threshold_quantile", "")),
                "tail_multiplier": scenario.get("tail_multiplier", ""),
                "delta_log_multiplier": scenario.get("delta", ""),
                "basin_bias_std": scenario.get("basin_bias_std", ""),
                "event_noise_std": scenario.get("event_noise_std", ""),
                "configured_realizations": scenario.get("realizations", 1 if not stochastic else ""),
                "realized_test_realizations": int(realized.get(name, 0)),
                "base_seed": scenario.get("seed", ""),
                "rng": "numpy.random.default_rng with stable SHA256-derived basin/scenario/realization seed" if stochastic else "none",
                "draw_scope": "one basin-level normal draw plus one event-level normal draw for each Q0.95 event" if stochastic else "deterministic",
                "basin_effect_sharing": "shared across all days and events within basin/scenario/realization" if stochastic else "",
                "event_effect_sharing": "shared across all days inside each Q0.95 event" if stochastic else "",
                "independence_assumption": "independent basin draws and independent event draws after deterministic seed construction" if stochastic else "not applicable",
                "target_sharing_across_models": "yes; score_from_target_cache uses one target cache per period/scenario/realization for all models",
                "zero_flow_handling": "exact zero flows are restored after transform",
                "negative_clipping": "np.maximum(perturbed, 0.0)",
                "nan_handling": "nonfinite original targets become NaN and are filtered before scoring",
                "monotonicity": "monotonic increasing in original discharge for fixed delta and nonnegative smooth tail weight; stochastic delta may increase or decrease event amplitude",
                "source": rel(scenarios_path),
            }
        )
    return pd.DataFrame(rows)


def event_signature(npz_path: Path) -> dict[str, Any]:
    with np.load(npz_path, allow_pickle=False) as data:
        pieces = [
            data["event_ids"].astype(str).tobytes(),
            data["event_offsets"].tobytes(),
            data["event_lengths"].tobytes(),
            data["event_positions_flat"].tobytes(),
            data["event_peak_positions"].tobytes(),
        ]
        digest = hashlib.sha256(b"".join(pieces)).hexdigest()
        return {
            "event_count": int(data["event_lengths"].size),
            "event_basin_count": int(np.unique(data["event_basin_ids"].astype(str)).size),
            "signature": digest,
        }


def build_event_definition_audit() -> str:
    target_root = FULL_EVAL / "target_cache"
    original = target_root / "test__original__r000.npz"
    original_sig = event_signature(original)
    comparisons: list[str] = []
    for npz in sorted(target_root.glob("test__*.npz")):
        if npz.name == original.name:
            continue
        sig = event_signature(npz)
        comparisons.append(
            f"| `{npz.stem}` | {sig['event_count']} | {sig['event_basin_count']} | {sig['signature'] == original_sig['signature']} |"
        )
    comparison_table = "\n".join(comparisons)
    return f"""# Event Definition Audit

## Source Files And Line Evidence

- Q0.95 stochastic perturbation events are constructed in `experiments/rating_curve_uncertainty/perturbation_utils.py:113-137` by contiguous finite `q >= threshold` runs, with `min_event_gap=1` and `min_event_length=1`.
- Stochastic scenario application in `experiments/rating_curve_uncertainty/evaluate_observation_uncertainty.py:808-821` creates a NumPy `default_rng` from `_stable_seed`, then calls `apply_event_coherent_stochastic_perturbation`.
- The stochastic perturbation itself uses one basin draw and one event draw per Q0.95 event in `experiments/rating_curve_uncertainty/perturbation_utils.py:155-181`.
- Q0.99 evaluation events are built for the target cache in `experiments/rating_curve_uncertainty/evaluate_observation_uncertainty_from_cache.py:423-478`.
- The target-cache builder writes one event mask array per period/scenario/realization in `experiments/rating_curve_uncertainty/evaluate_observation_uncertainty_from_cache.py:481-534`.
- All model jobs for a given period/scenario/realization are scored from that same target cache in `experiments/rating_curve_uncertainty/evaluate_observation_uncertainty_from_cache.py:1005-1023`.
- Event metrics read cached positions and peak positions without recomputing events per model in `experiments/rating_curve_uncertainty/evaluate_observation_uncertainty_from_cache.py:591-648`.

## Behavior

- Perturbation events use Q0.95 thresholds from the training-period observed-discharge threshold table, then apply those masks to the period target being perturbed.
- Evaluation events use Q0.99 thresholds computed from the canonical run's original observations restricted to finite, scoreable samples in each basin.
- Event masks are derived from original observations, not from perturbed targets. This is explicit in `evaluate_observation_uncertainty_from_cache.py:442-447`, where `basin_reference = run.observed[...]` and `identify_high_flow_events` is called on that reference.
- Event start and end dates are the first and last cached positions in each fixed Q0.99 event (`evaluate_observation_uncertainty_from_cache.py:457-464`).
- Peak-day selection is also fixed from the original observation event: `peak_position = positions[argmax(reference_event)]` in `evaluate_observation_uncertainty_from_cache.py:452-453`.
- The event peak day cannot move across scenarios or models in the current cached workflow. The observed peak value used for scoring is read from the perturbed target at that fixed peak position.
- Basins with no finite scoreable observations or no Q0.99 event are skipped and emit no event rows. In the current test-period target cache, all 531 basins have at least one cached Q0.99 event.
- Event-to-basin aggregation for Figure 4 is not part of the full evaluator; it is a manuscript-figure QC aggregation: event rows are averaged within basin-model-realization, then stochastic realizations are collapsed to the basin-model median.

## Target-Cache Mask Consistency Check

Reference cache: `{rel(original)}` has {original_sig['event_count']} events across {original_sig['event_basin_count']} basins.

| test target cache | events | basins | identical event ids/positions/peaks to original |
|---|---:|---:|---|
{comparison_table}
"""


def build_perturbation_reproducibility_audit(param_df: pd.DataFrame) -> str:
    stochastic_rows = param_df[param_df["type"] == "stochastic"]
    stochastic_text = "; ".join(
        f"{row.scenario}: sigma_basin={row.basin_bias_std}, sigma_event={row.event_noise_std}, base_seed={row.base_seed}, configured={row.configured_realizations}, realized_test={row.realized_test_realizations}"
        for row in stochastic_rows.itertuples(index=False)
    )
    return f"""# Perturbation Reproducibility Audit

## Exact Numerical Parameters

- Epsilon is `1.0e-6`, from `experiments/rating_curve_uncertainty/perturbation_scenarios.yml:1` and the module default in `experiments/rating_curve_uncertainty/perturbation_utils.py:11`.
- Deterministic scenarios use log multipliers: `log(0.8) = -0.22314355131420976`, `log(1.2) = 0.1823215567939546`, and `log(1.5) = 0.4054651081081644`.
- Stochastic parameters: {stochastic_text}.
- The YAML declares 20 stochastic realizations, but the current full-evaluation job registry contains five test realizations for each stochastic scenario. This matches `evaluate_observation_uncertainty_from_cache.py:1039`, where the CLI default is `--stochastic-realizations 5`.

## Implementation Details

- The deterministic transform is `(original + eps) * exp(delta * tail_weight) - eps`, followed by nonnegative clipping, NaN propagation for nonfinite original values, and restoration of exact zero flows (`perturbation_utils.py:96-104`).
- The tail weight is a smoothstep function between the basin's Q0.80 and Q0.99 thresholds; values below Q0.80 receive weight 0 and values at or above Q0.99 receive weight 1 (`perturbation_utils.py:64-83`).
- If the high threshold is not greater than the low threshold, the weight degenerates to an indicator at or above the high threshold (`perturbation_utils.py:75-77`).
- Stochastic perturbations use the same Q0.80/Q0.99 tail weight, Q0.95 event masks, one basin-level normal draw, and one event-level normal draw per Q0.95 event (`perturbation_utils.py:155-181`).
- Random seeds are deterministic functions of base seed, scenario name, basin id, and realization: SHA256-derived offset modulo 2^32 in `evaluate_observation_uncertainty.py:768-770`.
- Basin effects are shared across all days in the basin for a scenario/realization; event effects are shared across all days in each Q0.95 event.
- Draws are independent conditional on the deterministic seed construction. No cross-basin or cross-event covariance is represented.
- Identical perturbed targets are shared across models. The cache workflow builds one target cache per period/scenario/realization and scores all model jobs against it (`evaluate_observation_uncertainty_from_cache.py:963-1023`).
- For a fixed stochastic draw and fixed delta, the transform is monotone in the original discharge over each continuous tail-weight interval. Because stochastic deltas can be positive or negative, the scenario can either amplify or attenuate high-flow events.

## Inventory

See `perturbation_parameter_inventory.csv` for one row per scenario.
"""


def nested_get(cfg: dict[str, Any], path: list[str], default: Any = "") -> Any:
    value: Any = cfg
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return default
        value = value[key]
    return value


def cached_config_paths(cache_prefix: str, experiment: str, model: str) -> list[tuple[str, str, str, Path, dict[str, Any]]]:
    rows: list[tuple[str, str, str, Path, dict[str, Any]]] = []
    for metadata_path in sorted(PREDICTION_CACHE.glob(f"test__{cache_prefix}__seed*.json")):
        if "ensemble" in metadata_path.name:
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        config_path = REPO_ROOT / str(metadata.get("config_path", ""))
        rows.append((experiment, model, "NeuralHydrology", config_path, metadata))
    return rows


def list_config_paths() -> list[tuple[str, str, str, Path, dict[str, Any]]]:
    rows: list[tuple[str, str, str, Path, dict[str, Any]]] = []
    rows.extend(cached_config_paths("standard_cudalstm", "main deterministic LSTM", "standard_cudalstm"))
    rows.extend(cached_config_paths("classicallstm", "main quantile LSTM", "classicallstm"))
    for path in sorted((REPO_ROOT / "experiments" / "configs" / "dmg_aligned").glob("dmg_lstm_full_seed*.yaml")):
        rows.append(("data-driven dMG LSTM", "dmg_lstm", "dMG aligned benchmark", path, {}))
    for path in sorted((REPO_ROOT / "experiments" / "configs" / "dmg_aligned").glob("dhbv_full_seed*.yaml")):
        rows.append(("differentiable HBV", "dhbv", "dMG aligned benchmark", path, {}))
    for path in sorted((REPO_ROOT / "experiments" / "configs" / "region_holdout").glob("*_region*_seed*.yml")):
        model = "classicallstm_region_holdout" if path.name.startswith("classicallstm") else "standard_cudalstm_region_holdout"
        rows.append(("held-out-region runs", model, "NeuralHydrology", path, {}))
    return rows


def config_inventory_row(experiment: str, model: str, framework: str, path: Path, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    metadata = metadata or {}
    cfg = yaml_load(path)
    if framework == "NeuralHydrology":
        dynamic_inputs = cfg.get("dynamic_inputs", "")
        static_attributes = cfg.get("static_attributes", "")
        architecture = cfg.get("model", "")
        if cfg.get("quantiles"):
            architecture = f"{architecture}; quantiles={scalar(cfg.get('quantiles'))}; monotonic_quantiles={cfg.get('monotonic_quantiles', '')}"
        row = {
            "experiment": experiment,
            "model": model,
            "config_path": rel(path),
            "framework": framework,
            "framework_version": "",
            "architecture": architecture,
            "hidden_size": cfg.get("hidden_size", ""),
            "sequence_length": cfg.get("seq_length", ""),
            "dynamic_inputs": scalar(dynamic_inputs),
            "static_attributes": scalar(static_attributes),
            "normalization": cfg.get("normalization", ""),
            "loss": cfg.get("loss", ""),
            "optimizer": cfg.get("optimizer", ""),
            "learning_rate": scalar(cfg.get("learning_rate", "")),
            "batch_size": cfg.get("batch_size", ""),
            "epochs": cfg.get("epochs", ""),
            "checkpoint_selection": metadata.get("checkpoint", ""),
            "train_period": f"{cfg.get('train_start_date', '')} to {cfg.get('train_end_date', '')}",
            "validation_period": f"{cfg.get('validation_start_date', '')} to {cfg.get('validation_end_date', '')}",
            "test_period": f"{cfg.get('test_start_date', '')} to {cfg.get('test_end_date', '')}",
            "warmup": cfg.get("warmup", ""),
            "seeds": cfg.get("seed", ""),
            "source": "prediction cache metadata config_path" if metadata else "config file",
        }
    else:
        nn_name = nested_get(cfg, ["model", "nn", "name"])
        phy_name = nested_get(cfg, ["model", "phy", "name"])
        architecture = nn_name if not phy_name else f"{nn_name}; phy={scalar(phy_name)}"
        row = {
            "experiment": experiment,
            "model": model,
            "config_path": rel(path),
            "framework": framework,
            "framework_version": "",
            "architecture": architecture,
            "hidden_size": nested_get(cfg, ["model", "nn", "hidden_size"]),
            "sequence_length": nested_get(cfg, ["model", "rho"]),
            "dynamic_inputs": scalar(nested_get(cfg, ["model", "nn", "forcings"])),
            "static_attributes": scalar(nested_get(cfg, ["model", "nn", "attributes"])),
            "normalization": scalar(nested_get(cfg, ["model", "use_log_norm"])),
            "loss": nested_get(cfg, ["train", "loss_function", "name"]),
            "optimizer": nested_get(cfg, ["train", "optimizer", "name"]),
            "learning_rate": scalar(nested_get(cfg, ["train", "lr"])),
            "batch_size": nested_get(cfg, ["train", "batch_size"]),
            "epochs": nested_get(cfg, ["train", "epochs"]),
            "checkpoint_selection": nested_get(cfg, ["test", "test_epoch"]),
            "train_period": f"{nested_get(cfg, ['train', 'start_time'])} to {nested_get(cfg, ['train', 'end_time'])}",
            "validation_period": "",
            "test_period": f"{nested_get(cfg, ['test', 'start_time'])} to {nested_get(cfg, ['test', 'end_time'])}",
            "warmup": nested_get(cfg, ["model", "warmup"]),
            "seeds": cfg.get("seed", ""),
            "source": "config file",
        }
    required = [
        "framework_version",
        "architecture",
        "hidden_size",
        "sequence_length",
        "dynamic_inputs",
        "static_attributes",
        "normalization",
        "loss",
        "optimizer",
        "learning_rate",
        "batch_size",
        "epochs",
        "checkpoint_selection",
        "train_period",
        "validation_period",
        "test_period",
        "warmup",
        "seeds",
    ]
    missing = [field for field in required if scalar(row.get(field, "")) == ""]
    row["config_complete"] = len(missing) == 0
    row["missing_information"] = ";".join(missing)
    return row


def build_model_configuration_inventory() -> pd.DataFrame:
    return pd.DataFrame(
        config_inventory_row(experiment, model, framework, path, metadata)
        for experiment, model, framework, path, metadata in list_config_paths()
    )


def quantile_cache_rows() -> pd.DataFrame:
    baseline_path = RESULTS_ROOT / "ensemble_baseline_metrics.csv"
    baseline = read_csv(baseline_path)
    rows = baseline[
        (baseline["period"].isin(["test", "validation"]))
        & (baseline["model"].astype(str).str.contains("classicallstm"))
        & baseline["cache_file"].notna()
    ][["period", "model", "seed", "cache_file", "metadata_file"]].copy()
    return rows


def build_quantile_crossing_input_inventory() -> str:
    rows = quantile_cache_rows()
    lines = [
        "# Quantile Crossing Input Inventory",
        "",
        "This inventory checks whether inputs exist for a later crossing audit; it does not run the crossing analysis.",
        "",
        "| period | model | seed | cache file | q005/q010/q050/q090/q095 arrays | sample count | metadata file |",
        "|---|---|---|---|---|---:|---|",
    ]
    required = ["q005", "q010", "q050", "q090", "q095"]
    seed_available = False
    ensemble_available = False
    for row in rows.to_dict("records"):
        cache_file = REPO_ROOT / str(row["cache_file"])
        metadata_file = REPO_ROOT / str(row["metadata_file"])
        if not cache_file.exists():
            present = "missing"
            sample_count = ""
        else:
            with np.load(cache_file, allow_pickle=False) as data:
                present = "yes" if all(name in data.files for name in required) else "no"
                sample_count = int(data[required[0]].shape[0]) if present == "yes" else ""
        if str(row["seed"]) == "ensemble":
            ensemble_available = ensemble_available or present == "yes"
        else:
            seed_available = seed_available or present == "yes"
        lines.append(
            f"| {row['period']} | {row['model']} | {row['seed']} | `{rel(cache_file)}` | {present} | {sample_count} | `{rel(metadata_file)}` |"
        )
    lines.extend(
        [
            "",
            "## Finding",
            "",
            f"- Seed-level quantile predictions are available: {seed_available}.",
            f"- Ensemble-level quantile predictions are available: {ensemble_available}.",
            "- The deterministic ensemble cache has `qsim_mm_d` and `q050`, not the five quantile arrays, so it is not an input for q05 <= q10 <= q50 <= q90 <= q95 crossing checks.",
            "- The ensemble builder checks monotonicity after averaging quantile seeds in `experiments/rating_curve_uncertainty/build_ensemble_prediction_cache.py:203-222`, but the requested crossing analysis has not been run here.",
        ]
    )
    return "\n".join(lines) + "\n"


def source_map_summary() -> str:
    lines = [
        "## Source Map",
        "",
        "| manuscript object | authoritative source | code path | statistical unit |",
        "|---|---|---|---|",
        "| Table 3 / current main shift table | `full_eval_ensemble/metric_sensitivity_summary.csv` and `full_eval_ensemble/event_sensitivity_summary.csv` | `audit_perturbation_sensitivity.py:508-511`; `regenerate_manuscript_figures.py:477-501` | median over model-realization summary deltas; stochastic rows keep five realizations |",
        "| Figure 3 | `full_eval_ensemble/per_basin_metric_sensitivity.csv`; manuscript QC `figure_axis_audit.csv` | `regenerate_manuscript_figures.py:383-427`; QC collapse documented in `manuscript_figure_qc/figure_axis_audit.csv` | one basin-model-scenario value after stochastic median collapse |",
        "| Figure 4 | `full_eval_ensemble/event_metric_sensitivity.csv`; manuscript QC `figure_axis_audit.csv` | `regenerate_manuscript_figures.py:430-474`; QC collapse documented in `manuscript_figure_qc/figure_axis_audit.csv` | one basin-model-scenario value after within-basin event averaging and stochastic median collapse |",
        "| Figure 5 | same metric and event summary files as Table 3 | `regenerate_manuscript_figures.py:477-571` | summary median deltas, not basin-level CDF rows |",
        "| Table 4 / regional scaling diagnostic | manuscript `sections/03_results.tex:116-134`; analysis context correlation/scaling outputs | `manuscript_revision_context/sensitivity_driver_correlations.csv` and regional event summaries | descriptive regional medians and Spearman associations |",
        "| Table 6 / dMG perturbation shifts | `full_eval_dmg_aligned_epoch20/metric_sensitivity_summary.csv` and `event_sensitivity_summary.csv` | `regenerate_manuscript_figures.py:719-760` | median over dMG model-realization summary deltas |",
        "| Figure 7 / dMG sensitivity | `full_eval_dmg_aligned_epoch20/metric_sensitivity_deltas.csv` and `event_sensitivity_deltas.csv` | `regenerate_manuscript_figures.py:575-638` | plotted per-model median shifts for selected metrics/scenarios |",
        "| Regional correlations | `manuscript_revision_context/sensitivity_driver_correlations.csv` plus manuscript analysis context copy | `regional_summaries.py:123-200` for regional summaries; downstream correlation files are descriptive | basin-level or regional descriptive associations, not causal model estimates |",
        "| Stochastic realization summaries | `full_eval_ensemble/stochastic_realization_summary.csv` | `evaluate_observation_uncertainty_from_cache.py:1026-1048` controls five-realization scoring; summaries group by scenario/realization/metric | scenario-realization summaries pooled across models for pooled metrics |",
        "",
    ]
    return "\n".join(lines)


def build_audit_summary(
    trace: pd.DataFrame,
    panel_totals: dict[str, Any],
    estimands: pd.DataFrame,
    params: pd.DataFrame,
    configs: pd.DataFrame,
) -> str:
    fig3b = panel_totals["Figure 3 B"]
    missing_config_counts = (
        configs["missing_information"].str.split(";").explode().replace("", np.nan).dropna().value_counts()
    )
    missing_text = "; ".join(f"{idx}={int(value)}" for idx, value in missing_config_counts.items())
    table_pooling = estimands[
        (estimands["manuscript_object"] == "Table 3 / Figure 5")
        & (estimands["model_pooling"].str.contains("pooled", na=False))
    ]["panel_or_row"].tolist()
    stochastic_realized = params.set_index("scenario")["realized_test_realizations"].to_dict()
    lines = [
        "# Major Review Estimand Audit Summary",
        "",
        source_map_summary(),
        "## Findings",
        "",
        f"1. Figure 3B uses denominator {fig3b['current_total']} because the displayed population includes both `{POINT_MODEL}` and `{QUANTILE_MODEL}` after basin-model-scenario collapse. The quantile-only denominator is {fig3b['computed_correct_finite']}. This is an inappropriate deterministic-model-row inclusion caused by the Figure 3 mean-pinball model filter, not just a copied annotation.",
        "2. Deterministic and quantile central predictions are pooled in q0.50 NSE, q0.50 MAE, and peak q0.50 error summaries and CDF panels whenever both models are in the model filter.",
        f"3. Current Table 3 values are pooled across models for: {', '.join(table_pooling)}. They are medians over model-realization summary deltas, not medians of basin-level rows.",
        "4. Table 3/Figure 5 q0.95 upper miss rate and q0.95 event pinball are quantile-model only.",
        "5. Event masks use Q0.99 original-observation events for evaluation, with fixed start/end and fixed peak day across scenarios and models. Q0.95 events are used only inside stochastic perturbation construction.",
        "6. Epsilon is 1.0e-6. Stochastic perturbations use normal basin and event log-amplitude draws, SHA256-derived NumPy RNG seeds, one shared basin effect, and independent event effects.",
        "7. Identical stochastic targets are shared across models through `target_cache`; scoring jobs read the same target array for each period/scenario/realization.",
        f"8. Stochastic realizations in current full-eval output: {stochastic_realized}. The YAML declares 20, but the current scored output contains five test realizations for each stochastic scenario.",
        f"9. Missing model-configuration inventory fields across config rows: {missing_text}.",
        "10. Safe figure regeneration is blocked until the Figure 3B model filter is corrected, the plotting code is aligned with the manuscript QC collapse from raw rows to basin-model-scenario rows, and Table 3/Figure 5 labels or source summaries are revised to avoid unlabelled model pooling.",
        "",
        "## Output Files",
        "",
    ]
    for name in OUTPUT_NAMES:
        lines.append(f"- `{rel(OUT_DIR / name)}`")
    return "\n".join(lines) + "\n"


def write_outputs(outputs: dict[str, Any], overwrite_audit_outputs: bool = False) -> None:
    paths = [OUT_DIR / name for name in OUTPUT_NAMES]
    existing = [path for path in paths if path.exists()]
    if existing and not overwrite_audit_outputs:
        raise FileExistsError(
            "Refusing to overwrite existing audit outputs: "
            + ", ".join(rel(path) for path in existing)
        )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, content in outputs.items():
        path = OUT_DIR / name
        if isinstance(content, pd.DataFrame):
            content.to_csv(path, index=False)
        else:
            path.write_text(str(content), encoding="utf-8")


def main(overwrite_audit_outputs: bool = False) -> None:
    trace, panel_totals = build_figure_population_trace()
    estimands = build_estimand_population_audit(trace)
    params = build_perturbation_parameter_inventory()
    configs = build_model_configuration_inventory()
    event_md = build_event_definition_audit()
    perturbation_md = build_perturbation_reproducibility_audit(params)
    quantile_md = build_quantile_crossing_input_inventory()
    summary_md = build_audit_summary(trace, panel_totals, estimands, params, configs)
    outputs: dict[str, Any] = {
        "estimand_population_audit.csv": estimands,
        "figure_population_trace.csv": trace,
        "event_definition_audit.md": event_md,
        "perturbation_reproducibility_audit.md": perturbation_md,
        "perturbation_parameter_inventory.csv": params,
        "model_configuration_inventory.csv": configs,
        "quantile_crossing_input_inventory.md": quantile_md,
        "audit_summary.md": summary_md,
    }
    write_outputs(outputs, overwrite_audit_outputs=overwrite_audit_outputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--overwrite-audit-outputs",
        action="store_true",
        help="Replace only the fixed output files in the isolated audit directory.",
    )
    args = parser.parse_args()
    main(overwrite_audit_outputs=args.overwrite_audit_outputs)
