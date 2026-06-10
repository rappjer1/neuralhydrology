"""Audit dHBV observed targets against NeuralHydrology cache targets.

This script only reads existing prediction caches and writes diagnostic tables.
It does not modify raw CAMELS data, NeuralHydrology code, or existing dHBV
exports.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DHBV_EXPORT = ROOT / "experiments" / "results" / "dhbv" / "pretrained_full" / "dhbv_pretrained_full_predictions.npz"
DEFAULT_DHBV_CACHE = (
    ROOT
    / "experiments"
    / "results"
    / "rating_curve_uncertainty"
    / "prediction_cache_dhbv_pretrained"
    / "dmg_simulation__dhbv_pretrained__seedpretrained.npz"
)
DEFAULT_NH_CACHE = (
    ROOT
    / "experiments"
    / "results"
    / "rating_curve_uncertainty"
    / "prediction_cache"
    / "test__standard_cudalstm_ensemble__seedensemble.npz"
)
DEFAULT_NH_SECONDARY_CACHE = (
    ROOT
    / "experiments"
    / "results"
    / "rating_curve_uncertainty"
    / "prediction_cache"
    / "test__classicallstm_ensemble__seedensemble.npz"
)
DEFAULT_OUTPUT_DIR = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "full_eval_dhbv_overlap"
NEAR_ZERO = 1.0e-6
RELATIVE_THRESHOLD = 1.0e-6


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as loaded:
        return {name: np.asarray(loaded[name]) for name in loaded.files}


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                columns.append(key)
                seen.add(key)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    os.replace(tmp_path, path)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def _as_frame(arrays: dict[str, np.ndarray], observed_name: str, include_prediction: bool = False) -> pd.DataFrame:
    fields = {
        "basin_id": arrays["basin_id"].astype(str),
        "date": arrays["date"].astype(str),
        observed_name: np.asarray(arrays["observed_q_mm_d"], dtype=np.float64),
    }
    if include_prediction and "qsim_mm_d" in arrays:
        fields["qsim_mm_d"] = np.asarray(arrays["qsim_mm_d"], dtype=np.float64)
    if "sample_index_within_basin" in arrays:
        fields[f"{observed_name}_sample_index"] = np.asarray(arrays["sample_index_within_basin"], dtype=np.int64)
    return pd.DataFrame(fields)


def _check_duplicates(frame: pd.DataFrame, label: str) -> None:
    duplicate_count = int(frame.duplicated(["basin_id", "date"]).sum())
    if duplicate_count:
        raise ValueError(f"{label} has {duplicate_count} duplicate basin/date rows")


def _date_range(values: pd.Series) -> tuple[str, str]:
    strings = values.astype(str)
    return str(strings.min()), str(strings.max())


def _diff_stats(diff: np.ndarray, prefix: str = "") -> dict[str, Any]:
    values = np.asarray(diff, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {
            f"{prefix}count": 0,
            f"{prefix}median_abs_diff": math.nan,
            f"{prefix}mean_abs_diff": math.nan,
            f"{prefix}p90_abs_diff": math.nan,
            f"{prefix}p95_abs_diff": math.nan,
            f"{prefix}p99_abs_diff": math.nan,
            f"{prefix}max_abs_diff": math.nan,
        }
    abs_diff = np.abs(values)
    return {
        f"{prefix}count": int(values.size),
        f"{prefix}median_abs_diff": float(np.median(abs_diff)),
        f"{prefix}mean_abs_diff": float(np.mean(abs_diff)),
        f"{prefix}p90_abs_diff": float(np.percentile(abs_diff, 90.0)),
        f"{prefix}p95_abs_diff": float(np.percentile(abs_diff, 95.0)),
        f"{prefix}p99_abs_diff": float(np.percentile(abs_diff, 99.0)),
        f"{prefix}max_abs_diff": float(np.max(abs_diff)),
    }


def _fraction_rows(abs_diff: np.ndarray) -> dict[str, float]:
    thresholds = [1.0e-6, 1.0e-4, 1.0e-2, 0.1, 1.0]
    valid = np.asarray(abs_diff, dtype=np.float64)
    valid = valid[np.isfinite(valid)]
    return {
        f"fraction_abs_diff_gt_{threshold:g}": float(np.mean(valid > threshold)) if valid.size else math.nan
        for threshold in thresholds
    }


def _relative_diff(abs_diff: np.ndarray, nh_obs: np.ndarray, threshold: float) -> np.ndarray:
    obs = np.asarray(nh_obs, dtype=np.float64)
    diff = np.asarray(abs_diff, dtype=np.float64)
    valid = np.isfinite(obs) & np.isfinite(diff) & (np.abs(obs) > threshold)
    return diff[valid] / np.abs(obs[valid])


def _robust_scale(dhbv_obs: np.ndarray, nh_obs: np.ndarray, threshold: float) -> tuple[float, int]:
    x = np.asarray(dhbv_obs, dtype=np.float64)
    y = np.asarray(nh_obs, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y) & (np.abs(x) > threshold)
    if not np.any(valid):
        return math.nan, 0
    return float(np.median(y[valid] / x[valid])), int(np.sum(valid))


def _build_matched(dhbv: pd.DataFrame, nh: pd.DataFrame) -> pd.DataFrame:
    matched = dhbv.merge(nh, on=["basin_id", "date"], how="inner", validate="one_to_one")
    matched["date_dt"] = pd.to_datetime(matched["date"])
    matched["diff_nh_minus_dhbv"] = matched["nh_observed_q_mm_d"] - matched["dhbv_observed_q_mm_d"]
    matched["abs_diff"] = np.abs(matched["diff_nh_minus_dhbv"])
    return matched


def _lag_scan(dhbv: pd.DataFrame, nh: pd.DataFrame, min_lag: int = -7, max_lag: int = 7) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    nh_dates = pd.to_datetime(nh["date"])
    for lag in range(min_lag, max_lag + 1):
        shifted = nh.copy()
        # Positive lag means compare dHBV date D to NH target on D + lag.
        shifted["date"] = (nh_dates - pd.to_timedelta(lag, unit="D")).dt.strftime("%Y-%m-%d")
        matched = dhbv.merge(shifted, on=["basin_id", "date"], how="inner", validate="one_to_one")
        diff = np.asarray(matched["nh_observed_q_mm_d"] - matched["dhbv_observed_q_mm_d"], dtype=np.float64)
        row = {"nh_date_offset_days": lag, "matched_row_count": int(len(matched))}
        row.update(_diff_stats(diff))
        rows.append(row)
    return rows


def _by_basin(matched: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for basin, group in matched.groupby("basin_id", sort=True):
        rel = _relative_diff(group["abs_diff"].to_numpy(), group["nh_observed_q_mm_d"].to_numpy(), RELATIVE_THRESHOLD)
        scale, scale_count = _robust_scale(
            group["dhbv_observed_q_mm_d"].to_numpy(),
            group["nh_observed_q_mm_d"].to_numpy(),
            RELATIVE_THRESHOLD,
        )
        scaled_abs_diff = np.abs(group["nh_observed_q_mm_d"].to_numpy() - scale * group["dhbv_observed_q_mm_d"].to_numpy())
        date_start, date_end = _date_range(group["date"])
        row = {
            "basin_id": basin,
            "sample_count": int(len(group)),
            "date_start": date_start,
            "date_end": date_end,
            "median_relative_diff": float(np.median(rel)) if rel.size else math.nan,
            "robust_scale_factor_nh_over_dhbv": scale,
            "scale_sample_count": scale_count,
            "scaled_median_abs_diff": float(np.nanmedian(scaled_abs_diff)) if scale_count else math.nan,
        }
        row.update(_diff_stats(group["diff_nh_minus_dhbv"].to_numpy()))
        rows.append(row)
    return rows


def _leap_rows(matched: pd.DataFrame) -> list[dict[str, Any]]:
    date = matched["date_dt"]
    masks = {
        "all_rows": np.full(len(matched), True),
        "feb_29": (date.dt.month == 2) & (date.dt.day == 29),
        "leap_year": date.dt.is_leap_year,
        "around_feb_29": date.dt.is_leap_year
        & (((date.dt.month == 2) & (date.dt.day >= 27)) | ((date.dt.month == 3) & (date.dt.day <= 2))),
        "not_feb_29": ~((date.dt.month == 2) & (date.dt.day == 29)),
    }
    rows = []
    for label, mask in masks.items():
        subset = matched.loc[mask]
        row = {"group": label, "row_count": int(len(subset))}
        row.update(_diff_stats(subset["diff_nh_minus_dhbv"].to_numpy()))
        rows.append(row)
    return rows


def _zero_missing_summary(matched: pd.DataFrame) -> dict[str, Any]:
    dhbv = matched["dhbv_observed_q_mm_d"].to_numpy(dtype=np.float64)
    nh = matched["nh_observed_q_mm_d"].to_numpy(dtype=np.float64)
    dhbv_zero = np.isfinite(dhbv) & (np.abs(dhbv) <= NEAR_ZERO)
    nh_zero = np.isfinite(nh) & (np.abs(nh) <= NEAR_ZERO)
    return {
        "dhbv_nan_count": int(np.sum(~np.isfinite(dhbv))),
        "nh_nan_count": int(np.sum(~np.isfinite(nh))),
        "both_near_zero_count": int(np.sum(dhbv_zero & nh_zero)),
        "dhbv_near_zero_nh_not_count": int(np.sum(dhbv_zero & ~nh_zero)),
        "nh_near_zero_dhbv_not_count": int(np.sum(nh_zero & ~dhbv_zero)),
        "one_near_zero_other_not_count": int(np.sum(dhbv_zero ^ nh_zero)),
    }


def _write_summary(
    path: Path,
    audit: dict[str, Any],
    lag_rows: list[dict[str, Any]],
    by_basin_rows: list[dict[str, Any]],
    leap_rows: list[dict[str, Any]],
) -> None:
    lag0 = next(row for row in lag_rows if row["nh_date_offset_days"] == 0)
    best_lag = min(lag_rows, key=lambda row: float(row["median_abs_diff"]))
    scale_values = np.asarray(
        [row["robust_scale_factor_nh_over_dhbv"] for row in by_basin_rows if np.isfinite(row["robust_scale_factor_nh_over_dhbv"])],
        dtype=np.float64,
    )
    scaled_values = np.asarray(
        [row["scaled_median_abs_diff"] for row in by_basin_rows if np.isfinite(row["scaled_median_abs_diff"])],
        dtype=np.float64,
    )
    lag_issue = best_lag["nh_date_offset_days"] != 0 and best_lag["median_abs_diff"] < 0.5 * lag0["median_abs_diff"]
    scaled_median = float(np.median(scaled_values)) if scaled_values.size else math.nan
    scale_iqr = float(np.percentile(scale_values, 75) - np.percentile(scale_values, 25)) if scale_values.size else math.nan
    scale_issue = bool(
        scale_values.size
        and abs(float(np.median(scale_values)) - 1.0) > 0.05
        and scaled_median < 0.5 * audit["median_abs_diff"]
    )
    worst_basins = sorted(by_basin_rows, key=lambda row: float(row["median_abs_diff"]), reverse=True)[:20]
    lines = [
        "# dHBV Target Alignment Audit",
        "",
        "## Inputs",
        "",
        f"- dHBV export: `{audit['dhbv_export']}`",
        f"- dHBV cache: `{audit['dhbv_cache']}`",
        f"- NeuralHydrology target cache: `{audit['nh_cache']}`",
        f"- Secondary NeuralHydrology cache: `{audit.get('nh_secondary_cache', 'not checked')}`",
        "",
        "## Exact Basin/Date Match",
        "",
        f"- dHBV rows: `{audit['dhbv_row_count']}`",
        f"- NH rows: `{audit['nh_row_count']}`",
        f"- Matched rows: `{audit['matched_row_count']}`",
        f"- Matched basins: `{audit['basin_count']}`",
        f"- Matched date range: `{audit['date_start']}` to `{audit['date_end']}`",
        f"- Per-basin sample count: median `{audit['per_basin_sample_count_median']}`, min `{audit['per_basin_sample_count_min']}`, max `{audit['per_basin_sample_count_max']}`",
        f"- Primary/secondary NH target max abs diff: `{audit.get('nh_secondary_max_abs_diff', math.nan):.6g}` mm/day",
        "",
        "## Target Difference",
        "",
        f"- Median abs diff: `{audit['median_abs_diff']:.6g}` mm/day",
        f"- Mean abs diff: `{audit['mean_abs_diff']:.6g}` mm/day",
        f"- p90/p95/p99 abs diff: `{audit['p90_abs_diff']:.6g}`, `{audit['p95_abs_diff']:.6g}`, `{audit['p99_abs_diff']:.6g}` mm/day",
        f"- Max abs diff: `{audit['max_abs_diff']:.6g}` mm/day",
        f"- Median relative diff where NH Q > {RELATIVE_THRESHOLD:g}: `{audit['median_relative_diff']:.6g}`",
        f"- Fraction abs diff > 1e-6 / 1e-4 / 1e-2 / 0.1 / 1.0 mm/day: `{audit['fraction_abs_diff_gt_1e-06']:.6g}`, `{audit['fraction_abs_diff_gt_0.0001']:.6g}`, `{audit['fraction_abs_diff_gt_0.01']:.6g}`, `{audit['fraction_abs_diff_gt_0.1']:.6g}`, `{audit['fraction_abs_diff_gt_1']:.6g}`",
        "",
        "## Lag Scan",
        "",
        "Positive lag means dHBV date D is compared to NH date D + lag.",
        f"- Lag 0 median abs diff: `{lag0['median_abs_diff']:.6g}` mm/day",
        f"- Best lag: `{best_lag['nh_date_offset_days']}` days with median abs diff `{best_lag['median_abs_diff']:.6g}` mm/day",
        f"- Date-lag issue flagged: `{lag_issue}`",
        "",
        "## Scale/Area Check",
        "",
        f"- Median per-basin scale factor NH/dHBV: `{float(np.median(scale_values)) if scale_values.size else math.nan:.6g}`",
        f"- Per-basin scale factor IQR: `{scale_iqr:.6g}`",
        f"- Median scaled per-basin median abs diff: `{scaled_median:.6g}` mm/day",
        f"- Scale/area issue flagged: `{scale_issue}`",
        "",
        "## Leap-Day And Zero Behavior",
        "",
    ]
    for row in leap_rows:
        lines.append(f"- `{row['group']}`: rows `{row['row_count']}`, median abs diff `{row['median_abs_diff']:.6g}`")
    lines.extend(
        [
            f"- dHBV near-zero while NH not: `{audit['dhbv_near_zero_nh_not_count']}`",
            f"- NH near-zero while dHBV not: `{audit['nh_near_zero_dhbv_not_count']}`",
            f"- One source near-zero and the other not: `{audit['one_near_zero_other_not_count']}`",
            "",
            "## Worst Basins By Median Abs Diff",
            "",
        ]
    )
    for row in worst_basins:
        lines.append(
            f"- `{row['basin_id']}`: median abs diff `{row['median_abs_diff']:.6g}`, "
            f"scale factor `{row['robust_scale_factor_nh_over_dhbv']:.6g}`, samples `{row['sample_count']}`"
        )
    lines.extend(
        [
            "",
            "## Decision Gate",
            "",
            f"1. Basin/date rows correctly aligned: `{audit['matched_row_count'] == audit['dhbv_row_count']}`",
            f"2. Target mismatch due to date offset: `{lag_issue}`",
            f"3. Target mismatch due to stable unit/area scaling: `{scale_issue}`",
            "4. Evaluating dHBV predictions against NH target is technically possible because exact basin/date keys match.",
            "5. Whether it is scientifically acceptable depends on baseline skill after the NH-target cache is built; forcings/preprocessing still differ.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def audit(args: argparse.Namespace) -> int:
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    dhbv_export = _load_npz(args.dhbv_export)
    dhbv_cache = _load_npz(args.dhbv_cache)
    nh_cache = _load_npz(args.nh_cache)
    dhbv = _as_frame(dhbv_export, "dhbv_observed_q_mm_d", include_prediction=True)
    dhbv_cache_frame = _as_frame(dhbv_cache, "dhbv_cache_observed_q_mm_d")
    nh = _as_frame(nh_cache, "nh_observed_q_mm_d")
    _check_duplicates(dhbv, "dHBV export")
    _check_duplicates(dhbv_cache_frame, "dHBV cache")
    _check_duplicates(nh, "NeuralHydrology cache")
    secondary_stats: dict[str, Any] = {}
    if args.nh_secondary_cache.exists():
        nh_secondary = _as_frame(_load_npz(args.nh_secondary_cache), "nh_secondary_observed_q_mm_d")
        _check_duplicates(nh_secondary, "Secondary NeuralHydrology cache")
        nh_compare = nh.merge(nh_secondary, on=["basin_id", "date"], how="inner", validate="one_to_one")
        secondary_diff = np.abs(
            nh_compare["nh_observed_q_mm_d"].to_numpy(dtype=np.float64)
            - nh_compare["nh_secondary_observed_q_mm_d"].to_numpy(dtype=np.float64)
        )
        secondary_stats = {
            "nh_secondary_cache": _relative(args.nh_secondary_cache.resolve()),
            "nh_secondary_matched_row_count": int(len(nh_compare)),
            "nh_secondary_median_abs_diff": float(np.median(secondary_diff)) if secondary_diff.size else math.nan,
            "nh_secondary_max_abs_diff": float(np.max(secondary_diff)) if secondary_diff.size else math.nan,
        }

    export_cache_match = dhbv.merge(dhbv_cache_frame, on=["basin_id", "date"], how="inner", validate="one_to_one")
    export_cache_abs_diff = np.abs(
        export_cache_match["dhbv_observed_q_mm_d"].to_numpy(dtype=np.float64)
        - export_cache_match["dhbv_cache_observed_q_mm_d"].to_numpy(dtype=np.float64)
    )
    matched = _build_matched(dhbv, nh)
    if matched.empty:
        raise ValueError("No exact basin/date matches between dHBV and NH caches")

    rel = _relative_diff(matched["abs_diff"].to_numpy(), matched["nh_observed_q_mm_d"].to_numpy(), RELATIVE_THRESHOLD)
    date_start, date_end = _date_range(matched["date"])
    sample_counts = matched.groupby("basin_id").size().to_numpy(dtype=np.int64)
    audit_row: dict[str, Any] = {
        "dhbv_export": _relative(args.dhbv_export.resolve()),
        "dhbv_cache": _relative(args.dhbv_cache.resolve()),
        "nh_cache": _relative(args.nh_cache.resolve()),
        "dhbv_row_count": int(len(dhbv)),
        "dhbv_cache_row_count": int(len(dhbv_cache_frame)),
        "nh_row_count": int(len(nh)),
        "matched_row_count": int(len(matched)),
        "basin_count": int(matched["basin_id"].nunique()),
        "date_start": date_start,
        "date_end": date_end,
        "per_basin_sample_count_median": float(np.median(sample_counts)),
        "per_basin_sample_count_min": int(np.min(sample_counts)),
        "per_basin_sample_count_max": int(np.max(sample_counts)),
        "median_relative_diff": float(np.median(rel)) if rel.size else math.nan,
        "dhbv_export_cache_matched_row_count": int(len(export_cache_match)),
        "dhbv_export_cache_max_abs_diff": float(np.max(export_cache_abs_diff)) if export_cache_abs_diff.size else math.nan,
        "dhbv_export_cache_median_abs_diff": float(np.median(export_cache_abs_diff)) if export_cache_abs_diff.size else math.nan,
    }
    audit_row.update(secondary_stats)
    audit_row.update(_diff_stats(matched["diff_nh_minus_dhbv"].to_numpy()))
    audit_row.update(_fraction_rows(matched["abs_diff"].to_numpy()))
    audit_row.update(_zero_missing_summary(matched))

    by_basin_rows = _by_basin(matched)
    lag_rows = _lag_scan(dhbv, nh)
    leap_rows = _leap_rows(matched)
    worst_rows = matched.sort_values("abs_diff", ascending=False).head(20)

    _write_csv(output_dir / "dhbv_target_alignment_audit.csv", [audit_row])
    _write_csv(output_dir / "dhbv_target_alignment_by_basin.csv", by_basin_rows)
    _write_csv(output_dir / "dhbv_target_alignment_lag_scan.csv", lag_rows)
    _write_csv(output_dir / "dhbv_target_alignment_leap_zero_summary.csv", leap_rows + [{"group": "zero_missing", **_zero_missing_summary(matched)}])
    _write_csv(
        output_dir / "dhbv_target_alignment_worst_rows.csv",
        [
            {
                "basin_id": row["basin_id"],
                "date": row["date"],
                "dhbv_observed_q_mm_d": row["dhbv_observed_q_mm_d"],
                "nh_observed_q_mm_d": row["nh_observed_q_mm_d"],
                "qsim_mm_d": row.get("qsim_mm_d", math.nan),
                "diff_nh_minus_dhbv": row["diff_nh_minus_dhbv"],
                "abs_diff": row["abs_diff"],
            }
            for row in worst_rows.to_dict("records")
        ],
    )
    _write_json(output_dir / "dhbv_target_alignment_audit.json", audit_row)
    _write_summary(output_dir / "dhbv_target_alignment_summary.md", audit_row, lag_rows, by_basin_rows, leap_rows)
    print(f"matched rows: {audit_row['matched_row_count']} / {audit_row['dhbv_row_count']}")
    print(
        "target median/p95/max abs diff: "
        f"{audit_row['median_abs_diff']:.6g} / {audit_row['p95_abs_diff']:.6g} / {audit_row['max_abs_diff']:.6g} mm/day"
    )
    print(f"wrote audit summary: {_relative(output_dir / 'dhbv_target_alignment_summary.md')}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dhbv-export", type=Path, default=DEFAULT_DHBV_EXPORT)
    parser.add_argument("--dhbv-cache", type=Path, default=DEFAULT_DHBV_CACHE)
    parser.add_argument("--nh-cache", type=Path, default=DEFAULT_NH_CACHE)
    parser.add_argument("--nh-secondary-cache", type=Path, default=DEFAULT_NH_SECONDARY_CACHE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    try:
        return audit(args)
    except Exception as exc:
        print(f"audit_dhbv_target_alignment failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
