"""Compare dMG-aligned epoch20 and epoch50 seed111 results.

The comparison uses separate cache/evaluation directories and does not mutate
the epoch20 benchmark. Epoch50 baseline metrics are recomputed from cache NPZs
so the report remains complete even if a later single-model resume overwrote a
metrics CSV.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]

DEFAULT_EPOCH20_CACHE = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "prediction_cache_dmg_aligned_epoch20"
DEFAULT_EPOCH20_ENSEMBLE_EVAL = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "full_eval_dmg_aligned_epoch20"
DEFAULT_EPOCH20_SEED_EVAL = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "full_eval_dmg_aligned_seed111_epoch20_seedonly"
DEFAULT_EPOCH50_CACHE = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "prediction_cache_dmg_aligned_seed111_epoch50"
DEFAULT_EPOCH50_EVAL = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "full_eval_dmg_aligned_seed111_epoch50"
DEFAULT_OUTPUT_DIR = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "training_sufficiency"
DEFAULT_FIGURE_DIR = ROOT / "experiments" / "figures" / "rating_curve_uncertainty" / "training_sufficiency"

PERIOD = "dmg_simulation"
SEED = "111"
MODELS = ["dmg_lstm", "dhbv"]
SCENARIOS = [
    "tail_flatten_20",
    "tail_amplify_20",
    "tail_amplify_50",
    "tail_stochastic_moderate",
    "tail_stochastic_strong",
]
BASELINE_THRESHOLDS = {
    "aggregate_nse": 0.03,
    "aggregate_mae": 0.05,
    "median_per_basin_nse": 0.03,
}
SENSITIVITY_METRICS = {
    "qsim_nse_shift": "q50_nse",
    "qsim_mae_shift": "q50_mae",
    "basin_p99_peak_error_shift": "median_basin_p99_peak_q50_abs_error",
}


@dataclass(frozen=True)
class BaselineRecord:
    label: str
    model: str
    seed: str
    metrics: dict[str, float]
    sample_count: int
    basin_count: int


def rel(path: Path | None) -> str:
    if path is None:
        return ""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except Exception:
        return str(path)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fnum(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _metric_values(obs_values: np.ndarray, pred_values: np.ndarray) -> dict[str, float]:
    obs = np.asarray(obs_values, dtype=np.float64)
    pred = np.asarray(pred_values, dtype=np.float64)
    valid = np.isfinite(obs) & np.isfinite(pred)
    obs = obs[valid]
    pred = pred[valid]
    if obs.size < 2:
        return {"sample_count": float(obs.size), "nse": math.nan, "kge": math.nan, "mae": math.nan, "rmse": math.nan, "bias": math.nan}
    err = pred - obs
    denom = float(np.sum((obs - np.mean(obs)) ** 2))
    nse = math.nan if denom == 0 else 1.0 - float(np.sum(err**2)) / denom
    corr = float(np.corrcoef(obs, pred)[0, 1]) if np.std(obs) > 0 and np.std(pred) > 0 else math.nan
    alpha = math.nan if np.std(obs) == 0 else float(np.std(pred) / np.std(obs))
    beta = math.nan if np.mean(obs) == 0 else float(np.mean(pred) / np.mean(obs))
    kge = 1.0 - float(np.sqrt((corr - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))
    return {
        "sample_count": float(obs.size),
        "nse": float(nse),
        "kge": float(kge),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "bias": float(np.mean(err)),
    }


def compute_baseline_from_npz(path: Path, label: str, model: str, seed: str) -> BaselineRecord:
    arrays = np.load(path, allow_pickle=True)
    obs = np.asarray(arrays["observed_q_mm_d"], dtype=np.float64)
    pred = np.asarray(arrays["qsim_mm_d"], dtype=np.float64)
    basin_ids = arrays["basin_id"].astype(str)
    aggregate = _metric_values(obs, pred)
    per_basin_nse: list[float] = []
    per_basin_kge: list[float] = []
    per_basin_mae: list[float] = []
    for basin in np.unique(basin_ids):
        mask = basin_ids == basin
        metrics = _metric_values(obs[mask], pred[mask])
        per_basin_nse.append(metrics["nse"])
        per_basin_kge.append(metrics["kge"])
        per_basin_mae.append(metrics["mae"])
    metrics = {
        "aggregate_nse": aggregate["nse"],
        "aggregate_kge": aggregate["kge"],
        "aggregate_mae": aggregate["mae"],
        "aggregate_rmse": aggregate["rmse"],
        "aggregate_bias": aggregate["bias"],
        "median_per_basin_nse": float(np.nanmedian(per_basin_nse)),
        "median_per_basin_kge": float(np.nanmedian(per_basin_kge)),
        "median_per_basin_mae": float(np.nanmedian(per_basin_mae)),
    }
    return BaselineRecord(
        label=label,
        model=model,
        seed=seed,
        metrics=metrics,
        sample_count=int(aggregate["sample_count"]),
        basin_count=int(len(np.unique(basin_ids))),
    )


def load_epoch20_baselines(path: Path) -> dict[tuple[str, str], BaselineRecord]:
    records: dict[tuple[str, str], BaselineRecord] = {}
    for row in read_csv(path):
        model = row["model_name"]
        seed = row["seed"]
        label = "epoch20_ensemble" if seed == "ensemble" else f"epoch20_seed{seed}"
        metrics = {
            "aggregate_nse": fnum(row.get("aggregate_nse")),
            "aggregate_kge": fnum(row.get("aggregate_kge")),
            "aggregate_mae": fnum(row.get("aggregate_mae")),
            "aggregate_rmse": fnum(row.get("aggregate_rmse")),
            "aggregate_bias": fnum(row.get("aggregate_bias")),
            "median_per_basin_nse": fnum(row.get("median_per_basin_nse")),
            "median_per_basin_kge": fnum(row.get("median_per_basin_kge")),
            "median_per_basin_mae": fnum(row.get("median_per_basin_mae")),
        }
        records[(model, seed)] = BaselineRecord(
            label=label,
            model=model,
            seed=seed,
            metrics=metrics,
            sample_count=int(float(row.get("sample_count", "0"))),
            basin_count=int(float(row.get("basin_count", "0"))),
        )
    return records


def epoch50_cache_path(cache_dir: Path, model: str) -> Path:
    return cache_dir / f"{PERIOD}__{model}__seed{SEED}.npz"


def load_epoch50_baselines(cache_dir: Path) -> dict[str, BaselineRecord]:
    records: dict[str, BaselineRecord] = {}
    for model in MODELS:
        path = epoch50_cache_path(cache_dir, model)
        if not path.exists():
            raise FileNotFoundError(f"missing epoch50 cache for {model}: {path}")
        records[model] = compute_baseline_from_npz(path, "epoch50_seed111", model, SEED)
    return records


def baseline_comparison_rows(
    epoch20: dict[tuple[str, str], BaselineRecord],
    epoch50: dict[str, BaselineRecord],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    metric_names = [
        "aggregate_nse",
        "aggregate_kge",
        "aggregate_mae",
        "aggregate_rmse",
        "aggregate_bias",
        "median_per_basin_nse",
        "median_per_basin_kge",
        "median_per_basin_mae",
    ]
    for model in MODELS:
        candidate = epoch50[model]
        references = [
            epoch20[(model, SEED)],
            epoch20[(f"{model}_ensemble", "ensemble")],
        ]
        for ref in references:
            row: dict[str, Any] = {
                "model": model,
                "candidate_label": candidate.label,
                "reference_label": ref.label,
                "candidate_sample_count": candidate.sample_count,
                "reference_sample_count": ref.sample_count,
                "candidate_basin_count": candidate.basin_count,
                "reference_basin_count": ref.basin_count,
            }
            for metric in metric_names:
                cand_value = candidate.metrics[metric]
                ref_value = ref.metrics[metric]
                row[f"candidate_{metric}"] = cand_value
                row[f"reference_{metric}"] = ref_value
                row[f"delta_{metric}"] = cand_value - ref_value
            row["exceeds_nse_threshold"] = abs(row["delta_aggregate_nse"]) > BASELINE_THRESHOLDS["aggregate_nse"]
            row["exceeds_mae_threshold"] = abs(row["delta_aggregate_mae"]) > BASELINE_THRESHOLDS["aggregate_mae"]
            row["exceeds_median_nse_threshold"] = abs(row["delta_median_per_basin_nse"]) > BASELINE_THRESHOLDS["median_per_basin_nse"]
            row["any_material_baseline_change"] = (
                row["exceeds_nse_threshold"] or row["exceeds_mae_threshold"] or row["exceeds_median_nse_threshold"]
            )
            rows.append(row)
    return rows


def load_scenario_rows(eval_dir: Path, label: str, model_map: dict[str, str]) -> list[dict[str, Any]]:
    path = eval_dir / "scenario_metric_summary.csv"
    rows = read_csv(path)
    if not rows:
        raise FileNotFoundError(f"missing or empty scenario_metric_summary.csv in {eval_dir}")
    out: list[dict[str, Any]] = []
    for row in rows:
        model = row.get("model", "")
        if model not in model_map:
            continue
        out.append(
            {
                "label": label,
                "model": model_map[model],
                "source_model": model,
                "scenario": row["scenario"],
                "q50_nse": fnum(row.get("q50_nse")),
                "q50_mae": fnum(row.get("q50_mae")),
                "median_basin_p99_peak_q50_abs_error": fnum(row.get("median_basin_p99_peak_q50_abs_error")),
            }
        )
    return out


def average_by_label_model_scenario(rows: list[dict[str, Any]]) -> dict[tuple[str, str, str], dict[str, float]]:
    grouped: dict[tuple[str, str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = (row["label"], row["model"], row["scenario"])
        for source_metric in SENSITIVITY_METRICS.values():
            value = row[source_metric]
            if math.isfinite(value):
                grouped[key][source_metric].append(value)
    averaged: dict[tuple[str, str, str], dict[str, float]] = {}
    for key, values_by_metric in grouped.items():
        averaged[key] = {}
        for metric, values in values_by_metric.items():
            averaged[key][metric] = float(np.mean(values)) if values else math.nan
    return averaged


def sensitivity_shift_rows(
    epoch20_seed_eval: Path,
    epoch20_ensemble_eval: Path,
    epoch50_eval: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    rows.extend(load_scenario_rows(epoch20_seed_eval, "epoch20_seed111", {"dmg_lstm": "dmg_lstm", "dhbv": "dhbv"}))
    rows.extend(
        load_scenario_rows(
            epoch20_ensemble_eval,
            "epoch20_ensemble",
            {"dmg_lstm_ensemble": "dmg_lstm", "dhbv_ensemble": "dhbv"},
        )
    )
    rows.extend(load_scenario_rows(epoch50_eval, "epoch50_seed111", {"dmg_lstm": "dmg_lstm", "dhbv": "dhbv"}))
    values = average_by_label_model_scenario(rows)

    shift_rows: list[dict[str, Any]] = []
    for label in ["epoch20_seed111", "epoch20_ensemble", "epoch50_seed111"]:
        for model in MODELS:
            original = values.get((label, model, "original"), {})
            for scenario in SCENARIOS:
                scenario_values = values.get((label, model, scenario), {})
                row: dict[str, Any] = {"label": label, "model": model, "scenario": scenario}
                for out_metric, source_metric in SENSITIVITY_METRICS.items():
                    row[out_metric] = scenario_values.get(source_metric, math.nan) - original.get(source_metric, math.nan)
                shift_rows.append(row)

    diagnostics: dict[str, Any] = {}
    for reference in ["epoch20_seed111", "epoch20_ensemble"]:
        diagnostics[reference] = {}
        for model in MODELS:
            diagnostics[reference][model] = {}
            for metric in SENSITIVITY_METRICS:
                ref = [
                    row[metric]
                    for row in shift_rows
                    if row["label"] == reference and row["model"] == model and row["scenario"] in SCENARIOS
                ]
                cand = [
                    row[metric]
                    for row in shift_rows
                    if row["label"] == "epoch50_seed111" and row["model"] == model and row["scenario"] in SCENARIOS
                ]
                corr = vector_corr(ref, cand)
                ref_order = scenario_order(shift_rows, reference, model, metric)
                cand_order = scenario_order(shift_rows, "epoch50_seed111", model, metric)
                diagnostics[reference][model][metric] = {
                    "correlation": corr,
                    "scenario_order_unchanged": ref_order == cand_order,
                    "reference_order": ref_order,
                    "candidate_order": cand_order,
                }

    for label in ["epoch20_seed111", "epoch20_ensemble", "epoch50_seed111"]:
        for scenario in SCENARIOS:
            by_model = {
                row["model"]: row
                for row in shift_rows
                if row["label"] == label and row["scenario"] == scenario
            }
            if "dmg_lstm" not in by_model or "dhbv" not in by_model:
                continue
            diff_row: dict[str, Any] = {"label": label, "model": "dhbv_minus_dmg_lstm", "scenario": scenario}
            for metric in SENSITIVITY_METRICS:
                diff_row[metric] = by_model["dhbv"][metric] - by_model["dmg_lstm"][metric]
            shift_rows.append(diff_row)
    return shift_rows, diagnostics


def vector_corr(a: list[float], b: list[float]) -> float:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    mask = np.isfinite(arr_a) & np.isfinite(arr_b)
    arr_a = arr_a[mask]
    arr_b = arr_b[mask]
    if arr_a.size < 2 or np.std(arr_a) == 0 or np.std(arr_b) == 0:
        return math.nan
    return float(np.corrcoef(arr_a, arr_b)[0, 1])


def scenario_order(rows: list[dict[str, Any]], label: str, model: str, metric: str) -> list[str]:
    values = [
        (row["scenario"], row[metric])
        for row in rows
        if row["label"] == label and row["model"] == model and row["scenario"] in SCENARIOS and math.isfinite(row[metric])
    ]
    return [scenario for scenario, _ in sorted(values, key=lambda item: item[1])]


def write_figures(
    baseline_rows: list[dict[str, Any]],
    sensitivity_rows: list[dict[str, Any]],
    figure_dir: Path,
) -> list[Path]:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return []
    figure_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    labels = ["epoch20 seed111", "epoch50 seed111", "epoch20 ensemble"]
    colors = {"dmg_lstm": "#4C78A8", "dhbv": "#72B7B2"}
    for ax, metric, title in [
        (axes[0], "aggregate_nse", "Aggregate NSE"),
        (axes[1], "aggregate_mae", "Aggregate MAE"),
    ]:
        x = np.arange(len(labels))
        width = 0.34
        for i, model in enumerate(MODELS):
            values = []
            for label in labels:
                if label == "epoch50 seed111":
                    row = next(r for r in baseline_rows if r["model"] == model and r["reference_label"] == "epoch20_seed111")
                    values.append(row[f"candidate_{metric}"])
                elif label == "epoch20 seed111":
                    row = next(r for r in baseline_rows if r["model"] == model and r["reference_label"] == "epoch20_seed111")
                    values.append(row[f"reference_{metric}"])
                else:
                    row = next(r for r in baseline_rows if r["model"] == model and r["reference_label"] == "epoch20_ensemble")
                    values.append(row[f"reference_{metric}"])
            ax.bar(x + (i - 0.5) * width, values, width=width, label=model, color=colors[model])
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("dMG epoch20 vs epoch50 baseline comparison")
    fig.tight_layout()
    pdf = figure_dir / "dmg_epoch20_vs_epoch50_baseline.pdf"
    png = figure_dir / "dmg_epoch20_vs_epoch50_baseline.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=300)
    plt.close(fig)
    paths.extend([pdf, png])

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for ax, metric, title in [
        (axes[0], "qsim_mae_shift", "qsim MAE shift"),
        (axes[1], "basin_p99_peak_error_shift", "Basin-p99 peak-error shift"),
    ]:
        labels_for_plot = ["epoch20_seed111", "epoch50_seed111", "epoch20_ensemble"]
        x = np.arange(len(SCENARIOS))
        width = 0.24
        for idx, label in enumerate(labels_for_plot):
            values = [
                next(
                    (
                        row[metric]
                        for row in sensitivity_rows
                        if row["label"] == label and row["model"] == "dhbv" and row["scenario"] == scenario
                    ),
                    math.nan,
                )
                for scenario in SCENARIOS
            ]
            ax.bar(x + (idx - 1) * width, values, width=width, label=label)
        ax.axhline(0, color="#333333", lw=0.8)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([short_scenario(s) for s in SCENARIOS], rotation=20, ha="right")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("dHBV sensitivity stability across epoch20 and epoch50")
    fig.tight_layout()
    pdf = figure_dir / "dmg_epoch20_vs_epoch50_sensitivity.pdf"
    png = figure_dir / "dmg_epoch20_vs_epoch50_sensitivity.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=300)
    plt.close(fig)
    paths.extend([pdf, png])
    return paths


def short_scenario(name: str) -> str:
    return {
        "tail_flatten_20": "Flatten 20",
        "tail_amplify_20": "Amplify 20",
        "tail_amplify_50": "Amplify 50",
        "tail_stochastic_moderate": "Stoch. mod.",
        "tail_stochastic_strong": "Stoch. strong",
    }.get(name, name)


def material_baseline(rows: list[dict[str, Any]], reference_label: str) -> bool:
    return any(row["reference_label"] == reference_label and row["any_material_baseline_change"] for row in rows)


def sensitivity_stable(diagnostics: dict[str, Any], reference: str) -> bool:
    for model_values in diagnostics.get(reference, {}).values():
        event_diag = model_values.get("basin_p99_peak_error_shift", {})
        corr = event_diag.get("correlation", math.nan)
        order_same = bool(event_diag.get("scenario_order_unchanged", False))
        if not (math.isfinite(corr) and corr > 0.9 and order_same):
            return False
    return True


def write_report(
    output_dir: Path,
    baseline_rows: list[dict[str, Any]],
    sensitivity_rows: list[dict[str, Any]],
    diagnostics: dict[str, Any],
    figure_paths: list[Path],
) -> dict[str, Any]:
    material_vs_seed = material_baseline(baseline_rows, "epoch20_seed111")
    material_vs_ensemble = material_baseline(baseline_rows, "epoch20_ensemble")
    stable_vs_seed = sensitivity_stable(diagnostics, "epoch20_seed111")
    stable_vs_ensemble = sensitivity_stable(diagnostics, "epoch20_ensemble")
    run_more_seeds = material_vs_seed or not stable_vs_seed
    recommendation = {
        "baseline_material_change_vs_epoch20_seed111": material_vs_seed,
        "baseline_material_change_vs_epoch20_ensemble": material_vs_ensemble,
        "sensitivity_stable_vs_epoch20_seed111": stable_vs_seed,
        "sensitivity_stable_vs_epoch20_ensemble": stable_vs_ensemble,
        "run_seeds_222_333_to_epoch50": bool(run_more_seeds),
        "dmg_epoch20_defensible_as_robustness_check": bool((not material_vs_seed) and stable_vs_seed),
        "manuscript_recommendation": (
            "Keep epoch20 dMG as a robustness check with a sufficiency note."
            if (not material_vs_seed and stable_vs_seed)
            else "Do not strengthen dMG claims until more epoch50 seeds are run."
        ),
        "remaining_caveats": [
            "epoch50 is still not the documented dMG LSTM default of 300 epochs",
            "stylized perturbation and rating-curve uncertainty caveat remains",
            "dMG threshold basis remains cached simulation-period observations",
            "evaluation-only design does not test training with perturbed labels",
        ],
        "diagnostics": diagnostics,
    }
    (output_dir / "dmg_epoch20_vs_epoch50_seed111_recommendation.json").write_text(
        json.dumps(recommendation, indent=2), encoding="utf-8"
    )

    lines = [
        "# dMG Epoch20 vs Epoch50 Seed111 Comparison",
        "",
        "This report compares the dMG-aligned 50-epoch seed111 rerun against the 20-epoch seed111 runs and the 20-epoch seed ensemble. It does not modify the existing epoch20 benchmark.",
        "",
        "## Baseline Skill",
        "",
    ]
    for row in baseline_rows:
        lines.append(
            f"- {row['model']} {row['candidate_label']} vs {row['reference_label']}: "
            f"delta NSE={row['delta_aggregate_nse']:.4f}, "
            f"delta MAE={row['delta_aggregate_mae']:.4f} mm/day, "
            f"delta median basin NSE={row['delta_median_per_basin_nse']:.4f}; "
            f"material={row['any_material_baseline_change']}"
        )
    lines.extend(
        [
            "",
            "Thresholds: |delta NSE| > 0.03, |delta MAE| > 0.05 mm/day, or |delta median basin NSE| > 0.03.",
            "",
            "## Perturbation Sensitivity",
            "",
        ]
    )
    for reference, models in diagnostics.items():
        lines.append(f"### Epoch50 vs {reference}")
        lines.append("")
        for model, metrics in models.items():
            event_diag = metrics["basin_p99_peak_error_shift"]
            lines.append(
                f"- {model}: event peak-error pattern correlation={event_diag['correlation']:.4f}, "
                f"scenario ordering unchanged={event_diag['scenario_order_unchanged']}"
            )
        lines.append("")
    lines.extend(
        [
            "## Recommendation Answers",
            "",
            f"1. Did epoch50 materially improve baseline skill relative to epoch20? {'Yes' if material_vs_seed else 'No'} using the predefined thresholds against epoch20 seed111.",
            f"2. Did epoch50 materially change perturbation sensitivity? {'No' if stable_vs_seed else 'Yes'} for the seed111 event peak-error pattern.",
            f"3. Is the 20-epoch dMG block defensible as a robustness check? {'Yes' if recommendation['dmg_epoch20_defensible_as_robustness_check'] else 'Not without more evidence'}; it still should not be described as a full default dMG benchmark.",
            f"4. Should we run seeds 222 and 333 to epoch50? {'Yes' if run_more_seeds else 'Not required for a robustness-check claim; optional for stronger claims.'}",
            f"5. Should the manuscript remain at 20-epoch dMG with a sufficiency note? {recommendation['manuscript_recommendation']}",
            "6. Caveats that remain after epoch50: LSTM is not at default 300 epochs, perturbations are stylized, rating curves are not directly estimated, dMG thresholds use cached simulation-period observations, and the design perturbs evaluation targets only.",
            "",
            "## Output Files",
            "",
            f"- Metrics CSV: `{rel(output_dir / 'dmg_epoch20_vs_epoch50_seed111_metrics.csv')}`",
            f"- Sensitivity CSV: `{rel(output_dir / 'dmg_epoch20_vs_epoch50_seed111_sensitivity.csv')}`",
            f"- Recommendation JSON: `{rel(output_dir / 'dmg_epoch20_vs_epoch50_seed111_recommendation.json')}`",
        ]
    )
    if figure_paths:
        lines.append("- Figures:")
        for path in figure_paths:
            lines.append(f"  - `{rel(path)}`")
    (output_dir / "dmg_epoch20_vs_epoch50_seed111_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return recommendation


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epoch20-cache-dir", type=Path, default=DEFAULT_EPOCH20_CACHE)
    parser.add_argument("--epoch20-ensemble-eval-dir", type=Path, default=DEFAULT_EPOCH20_ENSEMBLE_EVAL)
    parser.add_argument("--epoch20-seed-eval-dir", type=Path, default=DEFAULT_EPOCH20_SEED_EVAL)
    parser.add_argument("--epoch50-cache-dir", type=Path, default=DEFAULT_EPOCH50_CACHE)
    parser.add_argument("--epoch50-eval-dir", type=Path, default=DEFAULT_EPOCH50_EVAL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURE_DIR)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    epoch20 = load_epoch20_baselines(args.epoch20_cache_dir / "baseline_metrics_by_seed_and_ensemble.csv")
    epoch50 = load_epoch50_baselines(args.epoch50_cache_dir)
    baseline_rows = baseline_comparison_rows(epoch20, epoch50)
    sensitivity_rows, diagnostics = sensitivity_shift_rows(
        args.epoch20_seed_eval_dir,
        args.epoch20_ensemble_eval_dir,
        args.epoch50_eval_dir,
    )
    figure_paths = write_figures(baseline_rows, sensitivity_rows, args.figure_dir)

    metric_fields = list(baseline_rows[0].keys()) if baseline_rows else []
    sensitivity_fields = ["label", "model", "scenario", "qsim_nse_shift", "qsim_mae_shift", "basin_p99_peak_error_shift"]
    write_csv(args.output_dir / "dmg_epoch20_vs_epoch50_seed111_metrics.csv", baseline_rows, metric_fields)
    write_csv(args.output_dir / "dmg_epoch20_vs_epoch50_seed111_sensitivity.csv", sensitivity_rows, sensitivity_fields)
    recommendation = write_report(args.output_dir, baseline_rows, sensitivity_rows, diagnostics, figure_paths)

    print(f"wrote {rel(args.output_dir / 'dmg_epoch20_vs_epoch50_seed111_metrics.csv')}")
    print(f"wrote {rel(args.output_dir / 'dmg_epoch20_vs_epoch50_seed111_sensitivity.csv')}")
    print(f"wrote {rel(args.output_dir / 'dmg_epoch20_vs_epoch50_seed111_summary.md')}")
    print(f"wrote {rel(args.output_dir / 'dmg_epoch20_vs_epoch50_seed111_recommendation.json')}")
    for path in figure_paths:
        print(f"wrote {rel(path)}")
    print(f"baseline material vs epoch20 seed111: {recommendation['baseline_material_change_vs_epoch20_seed111']}")
    print(f"sensitivity stable vs epoch20 seed111: {recommendation['sensitivity_stable_vs_epoch20_seed111']}")
    print(f"run seeds 222/333 to epoch50: {recommendation['run_seeds_222_333_to_epoch50']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
