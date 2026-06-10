"""Check whether dHBV smoke outputs can map to rating-curve cache fields."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SMOKE_DIR = ROOT / "experiments" / "results" / "dhbv" / "smoke"
DEFAULT_PRETRAINED_SMOKE_DIR = ROOT / "experiments" / "results" / "dhbv" / "pretrained_smoke"
DEFAULT_PRETRAINED_PREDICTIONS = DEFAULT_PRETRAINED_SMOKE_DIR / "dhbv_pretrained_smoke_predictions.npz"
DEFAULT_PRETRAINED_FULL_DIR = ROOT / "experiments" / "results" / "dhbv" / "pretrained_full"
DEFAULT_PRETRAINED_FULL_PREDICTIONS = DEFAULT_PRETRAINED_FULL_DIR / "dhbv_pretrained_full_predictions.npz"
DEFAULT_NH_CONFIG = ROOT / "experiments" / "configs" / "standard_lstm" / "standard_cudalstm_camels_static_seed111.yml"
DEFAULT_BASIN_FILE = ROOT / "examples" / "06-Finetuning" / "531_basin_list.txt"
DEFAULT_DHBV_CONFIG = ROOT / "external" / "generic_deltamodel" / "example" / "conf" / "config_dhbv.yaml"
DEFAULT_DHBV_OBS = ROOT / "external" / "generic_deltamodel" / "example" / "conf" / "observations" / "camels_531.yaml"
REQUIRED_FIELDS = ["basin_id", "sample_index_within_basin", "date", "observed_q_mm_d", "qsim_mm_d", "finite_observed", "finite_prediction"]


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def _read_basin_file(path: Path) -> list[str]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fp:
        return [line.strip() for line in fp if line.strip()]


def _parse_simple_yaml(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    active_list: str | None = None
    if not path.exists():
        return values
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if stripped.startswith("-") and active_list:
                item = stripped[1:].strip().strip('"')
                current = values.get(active_list, "")
                values[active_list] = item if not current else f"{current};{item}"
                continue
            active_list = None
            if ":" not in stripped:
                continue
            key, value = stripped.split(":", 1)
            key = key.strip()
            value = value.split("#", 1)[0].strip().strip('"')
            values[key] = value
            if value == "":
                active_list = key
    return values


def _fmt_date(value: str, source: str) -> str:
    if not value:
        return ""
    if source == "nh":
        return str(datetime.strptime(value, "%d/%m/%Y").date())
    return value[:10]


def _load_npz(path: Path) -> dict[str, np.ndarray] | None:
    if not path.exists():
        return None
    with np.load(path) as loaded:
        return {key: np.asarray(loaded[key]) for key in loaded.files}


def _array_status(arrays: dict[str, np.ndarray] | None, name: str) -> str:
    if arrays is None:
        return "missing"
    if name not in arrays:
        return "missing"
    values = arrays[name]
    finite = np.isfinite(values) if values.dtype.kind in {"f", "i", "u"} else np.ones(values.shape, dtype=bool)
    return f"present shape={list(values.shape)} finite={int(np.sum(finite))}/{values.size}"


def _metadata_for_dir(path: Path) -> dict[str, Any] | None:
    for name in (
        "dhbv_pretrained_full_metadata.json",
        "dhbv_pretrained_smoke_status.json",
        "dhbv_smoke_data_summary.json",
        "dhbv_smoke_status.json",
    ):
        payload = _read_json(path / name)
        if payload is not None:
            return payload
    return None


def _date_set(start: str, end: str) -> set[str]:
    if not start or not end:
        return set()
    current = datetime.strptime(start, "%Y-%m-%d").date()
    stop = datetime.strptime(end, "%Y-%m-%d").date()
    values = set()
    while current <= stop:
        values.add(str(current))
        current += timedelta(days=1)
    return values


def _date_relationship(sample_dates: set[str], start: str, end: str, label: str) -> str:
    expected = _date_set(start, end)
    if not expected:
        return f"{label}: unavailable"
    overlap = sample_dates.intersection(expected)
    if sample_dates == expected:
        return f"{label}: exact_match"
    if sample_dates and sample_dates.issubset(expected):
        return f"{label}: subset missing_expected_dates={len(expected - sample_dates)}"
    if expected.issubset(sample_dates):
        return f"{label}: superset extra_dates={len(sample_dates - expected)}"
    if overlap:
        return f"{label}: partial_overlap overlap_dates={len(overlap)} sample_only_dates={len(sample_dates - expected)} expected_only_dates={len(expected - sample_dates)}"
    return f"{label}: no_overlap"


def _duplicate_count(basins: np.ndarray, dates: np.ndarray) -> int:
    seen: set[tuple[str, str]] = set()
    duplicates = 0
    for basin, date in zip(basins.astype(str), dates.astype(str), strict=True):
        key = (basin, date)
        if key in seen:
            duplicates += 1
        else:
            seen.add(key)
    return duplicates


def _required_field_summary(arrays: dict[str, np.ndarray] | None) -> tuple[list[str], list[str]]:
    if arrays is None:
        return REQUIRED_FIELDS, []
    missing = [name for name in REQUIRED_FIELDS if name not in arrays]
    mismatched = []
    if not missing:
        expected = arrays["basin_id"].shape[0]
        for name in REQUIRED_FIELDS:
            if arrays[name].shape[0] != expected:
                mismatched.append(f"{name}: {arrays[name].shape[0]} != {expected}")
    return missing, mismatched


def build_report(smoke_dir: Path, nh_config: Path, basin_file: Path, predictions_path: Path | None = None) -> str:
    data_summary = _metadata_for_dir(smoke_dir)
    forward_summary = _read_json(smoke_dir / "dhbv_smoke_forward_summary.json")
    if forward_summary is None:
        forward_summary = _read_json(smoke_dir / "dhbv_pretrained_smoke_status.json")
    if forward_summary is None:
        forward_summary = _read_json(smoke_dir / "dhbv_pretrained_full_metadata.json")
    status_summary = _read_json(smoke_dir / "dhbv_smoke_status.json")
    if status_summary is None:
        status_summary = _read_json(smoke_dir / "dhbv_pretrained_smoke_status.json")
    if status_summary is None:
        status_summary = _read_json(smoke_dir / "dhbv_pretrained_full_metadata.json")
    if data_summary is None and status_summary is not None:
        data_summary = status_summary
    predictions_path = predictions_path or (smoke_dir / "dhbv_smoke_predictions.npz")
    arrays = _load_npz(predictions_path)
    nh = _parse_simple_yaml(nh_config)
    dhbv_config = _parse_simple_yaml(DEFAULT_DHBV_CONFIG)
    dhbv_obs = _parse_simple_yaml(DEFAULT_DHBV_OBS)
    nh_basins = set(_read_basin_file(basin_file))

    smoke_basins = []
    if data_summary and data_summary.get("basin_ids"):
        smoke_basins = [str(value) for value in data_summary.get("basin_ids", [])]
    elif status_summary and status_summary.get("basin_ids"):
        smoke_basins = [str(value) for value in status_summary.get("basin_ids", [])]
    elif arrays is not None and "basin_id" in arrays:
        smoke_basins = sorted(set(arrays["basin_id"].astype(str)))

    basin_overlap = sorted(set(smoke_basins).intersection(nh_basins))
    basin_missing = sorted(set(smoke_basins).difference(nh_basins))
    required_missing, shape_mismatch = _required_field_summary(arrays)

    duplicate_count = 0
    sample_date_min = ""
    sample_date_max = ""
    unique_date_count = 0
    count_min = count_max = 0
    count_uniform = False
    observed_min = observed_max = predicted_min = predicted_max = np.nan
    nonfinite_observed = nonfinite_prediction = 0
    finite_observed_mask_ok = finite_prediction_mask_ok = False
    validation_relation = "validation: unavailable"
    test_relation = "test: unavailable"
    if arrays is not None and "basin_id" in arrays and "date" in arrays:
        basin_values = arrays["basin_id"].astype(str)
        date_values = arrays["date"].astype(str)
        duplicate_count = _duplicate_count(basin_values, date_values)
        sample_dates = set(date_values.tolist())
        unique_date_count = len(sample_dates)
        if sample_dates:
            sample_date_min = min(sample_dates)
            sample_date_max = max(sample_dates)
        unique_basins, basin_counts = np.unique(basin_values, return_counts=True)
        if basin_counts.size:
            count_min = int(np.min(basin_counts))
            count_max = int(np.max(basin_counts))
            count_uniform = bool(count_min == count_max)
        if "observed_q_mm_d" in arrays:
            observed = np.asarray(arrays["observed_q_mm_d"], dtype=np.float64)
            nonfinite_observed = int(np.sum(~np.isfinite(observed)))
            observed_min = float(np.nanmin(observed))
            observed_max = float(np.nanmax(observed))
            if "finite_observed" in arrays:
                finite_observed_mask_ok = bool(np.array_equal(arrays["finite_observed"].astype(bool), np.isfinite(observed)))
        if "qsim_mm_d" in arrays:
            predicted = np.asarray(arrays["qsim_mm_d"], dtype=np.float64)
            nonfinite_prediction = int(np.sum(~np.isfinite(predicted)))
            predicted_min = float(np.nanmin(predicted))
            predicted_max = float(np.nanmax(predicted))
            if "finite_prediction" in arrays:
                finite_prediction_mask_ok = bool(np.array_equal(arrays["finite_prediction"].astype(bool), np.isfinite(predicted)))
        validation_relation = _date_relationship(
            sample_dates,
            _fmt_date(nh.get("validation_start_date", ""), "nh"),
            _fmt_date(nh.get("validation_end_date", ""), "nh"),
            "validation",
        )
        test_relation = _date_relationship(
            sample_dates,
            _fmt_date(nh.get("test_start_date", ""), "nh"),
            _fmt_date(nh.get("test_end_date", ""), "nh"),
            "test",
        )

    alignment_passed = bool(
        arrays is not None
        and not required_missing
        and not shape_mismatch
        and not basin_missing
        and duplicate_count == 0
        and count_uniform
        and nonfinite_observed == 0
        and nonfinite_prediction == 0
        and finite_observed_mask_ok
        and finite_prediction_mask_ok
    )

    lines = [
        "# dHBV Smoke Alignment Report",
        "",
        f"Smoke directory: `{_relative(smoke_dir)}`",
        f"Prediction NPZ: `{_relative(predictions_path)}`",
        f"NeuralHydrology reference config: `{_relative(nh_config)}`",
        f"Reference basin file: `{_relative(basin_file)}`",
        "",
        "## Status",
        "",
    ]
    if status_summary:
        lines.append(f"- Smoke status: `{status_summary.get('status', 'unknown')}`")
        missing = status_summary.get("missing_packages", [])
        if missing:
            lines.append(f"- Missing dependencies: `{', '.join(missing)}`")
    elif data_summary:
        lines.append("- Smoke data loading summary found.")
    else:
        lines.append("- Smoke data loading summary is missing.")

    lines.extend(
        [
            f"- Forward summary found: `{forward_summary is not None}`",
            f"- Prediction NPZ found: `{arrays is not None}`",
            "",
            "## Basin IDs",
            "",
            f"- dHBV smoke basin count: `{len(smoke_basins)}`",
            f"- NeuralHydrology reference basin count: `{len(nh_basins)}`",
            f"- Overlap count: `{len(basin_overlap)}`",
            f"- Smoke basins missing from reference list: `{', '.join(basin_missing) if basin_missing else 'none'}`",
            "",
            "## Periods",
            "",
            f"- dHBV smoke sim period: `{data_summary.get('sim_start', '') if data_summary else ''}` to `{data_summary.get('sim_end', '') if data_summary else ''}`",
            f"- dHBV smoke prediction period after warmup: `{data_summary.get('prediction_start_after_warmup', '') if data_summary else ''}` to `{data_summary.get('prediction_end_after_warmup', '') if data_summary else ''}`",
            f"- Prediction NPZ date range: `{sample_date_min}` to `{sample_date_max}`",
            f"- Prediction NPZ unique date count: `{unique_date_count}`",
            f"- NH validation period: `{_fmt_date(nh.get('validation_start_date', ''), 'nh')}` to `{_fmt_date(nh.get('validation_end_date', ''), 'nh')}`",
            f"- NH test period: `{_fmt_date(nh.get('test_start_date', ''), 'nh')}` to `{_fmt_date(nh.get('test_end_date', ''), 'nh')}`",
            f"- Date alignment with NH validation: `{validation_relation}`",
            f"- Date alignment with NH test: `{test_relation}`",
            "",
            "## Units",
            "",
            f"- dHBV observation input unit: `{data_summary.get('target_unit', '') if data_summary else dhbv_obs.get('target_unit', '')}`",
            f"- dHBV output unit: `{data_summary.get('output_unit', '') if data_summary else dhbv_config.get('output_unit', '')}`",
            f"- NH target variable: `{nh.get('target_variables') or 'QObs(mm/d)'}`",
            "- Rating-curve cache expected observed field: `observed_q_mm_d`",
            "- Rating-curve cache expected deterministic prediction field: `qsim_mm_d`",
            "",
            "## Sample Counts",
            "",
            f"- dHBV warmup days: `{data_summary.get('warmup_days', '') if data_summary else ''}`",
            f"- dHBV smoke sample count after warmup: `{data_summary.get('sample_count_after_warmup', '') if data_summary else ''}`",
            f"- Prediction NPZ sample count: `{arrays['basin_id'].size if arrays is not None and 'basin_id' in arrays else ''}`",
            f"- Sample count per basin min/max: `{count_min}` / `{count_max}`",
            f"- Uniform sample count per basin: `{count_uniform}`",
            "",
            "## Cache-Field Mapping",
            "",
            f"- `basin_id`: {_array_status(arrays, 'basin_id')}",
            f"- `sample_index_within_basin`: {_array_status(arrays, 'sample_index_within_basin')}",
            f"- `date`: {_array_status(arrays, 'date')}",
            f"- `observed_q_mm_d`: {_array_status(arrays, 'observed_q_mm_d')}",
            f"- `qsim_mm_d`: {_array_status(arrays, 'qsim_mm_d')}",
            f"- Required fields missing: `{', '.join(required_missing) if required_missing else 'none'}`",
            f"- Required field shape mismatches: `{', '.join(shape_mismatch) if shape_mismatch else 'none'}`",
            f"- Duplicate basin/date rows: `{duplicate_count}`",
            f"- Observed min/max mm/day: `{observed_min}` / `{observed_max}`",
            f"- Predicted min/max mm/day: `{predicted_min}` / `{predicted_max}`",
            f"- Nonfinite observed count: `{nonfinite_observed}`",
            f"- Nonfinite prediction count: `{nonfinite_prediction}`",
            f"- `finite_observed` mask matches values: `{finite_observed_mask_ok}`",
            f"- `finite_prediction` mask matches values: `{finite_prediction_mask_ok}`",
            "",
            "## Conclusion",
            "",
        ]
    )

    if arrays is None:
        lines.append("The dHBV smoke predictions are not available yet, so full cache-field alignment cannot be confirmed.")
    elif basin_missing:
        lines.append("The smoke predictions exist, but at least one basin is not in the NeuralHydrology 531-basin reference list.")
    else:
        required = ["basin_id", "sample_index_within_basin", "date", "observed_q_mm_d", "qsim_mm_d"]
        missing = [name for name in required if name not in arrays]
        if missing:
            lines.append(f"The smoke prediction file is missing required cache fields: `{', '.join(missing)}`.")
        elif not alignment_passed:
            lines.append("Alignment status: `failed`")
            lines.append("The prediction file exists but one or more required alignment checks failed.")
        else:
            lines.append("Alignment status: `passed`")
            lines.append("The smoke prediction file has the required deterministic cache mapping fields.")
            lines.append("This dHBV artifact may be imported to the separate dHBV cache directory, not the main `prediction_cache`.")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-dir", type=Path, default=DEFAULT_SMOKE_DIR)
    parser.add_argument("--predictions", type=Path, default=None, help="Prediction NPZ to validate instead of smoke-dir/dhbv_smoke_predictions.npz.")
    parser.add_argument("--nh-config", type=Path, default=DEFAULT_NH_CONFIG)
    parser.add_argument("--basin-file", type=Path, default=DEFAULT_BASIN_FILE)
    args = parser.parse_args()

    smoke_dir = args.smoke_dir.resolve()
    predictions_path = args.predictions.resolve() if args.predictions else None
    if (
        predictions_path is None
        and args.smoke_dir == DEFAULT_SMOKE_DIR
        and DEFAULT_PRETRAINED_FULL_PREDICTIONS.exists()
    ):
        smoke_dir = DEFAULT_PRETRAINED_FULL_DIR.resolve()
        predictions_path = DEFAULT_PRETRAINED_FULL_PREDICTIONS.resolve()
    elif (
        predictions_path is None
        and args.smoke_dir == DEFAULT_SMOKE_DIR
        and DEFAULT_PRETRAINED_PREDICTIONS.exists()
    ):
        smoke_dir = DEFAULT_PRETRAINED_SMOKE_DIR.resolve()
        predictions_path = DEFAULT_PRETRAINED_PREDICTIONS.resolve()
    elif predictions_path is not None and args.smoke_dir == DEFAULT_SMOKE_DIR:
        smoke_dir = predictions_path.parent.resolve()
    smoke_dir.mkdir(parents=True, exist_ok=True)
    report = build_report(smoke_dir, args.nh_config.resolve(), args.basin_file.resolve(), predictions_path)
    out_path = smoke_dir / "dhbv_alignment_report.md"
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text(report, encoding="utf-8")
    os.replace(tmp_path, out_path)
    print(f"wrote alignment report: {_relative(out_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
