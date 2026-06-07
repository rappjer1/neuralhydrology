from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


FENG_REGION_MAP = {
    "01": "Region 1",
    "02": "Region 1",
    "03": "Region 2",
    "06": "Region 2",
    "04": "Region 3",
    "05": "Region 3",
    "07": "Region 3",
    "09": "Region 4",
    "10": "Region 4",
    "08": "Region 5",
    "11": "Region 5",
    "12": "Region 5",
    "13": "Region 5",
    "14": "Region 6",
    "15": "Region 6",
    "16": "Region 6",
    "18": "Region 6",
    "17": "Region 7",
}
REGION_ORDER = [f"Region {idx}" for idx in range(1, 8)]
SCENARIO_ORDER = [
    "original",
    "tail_flatten_20",
    "tail_amplify_20",
    "tail_amplify_50",
    "tail_stochastic_moderate",
    "tail_stochastic_strong",
]
METRIC_DELTAS = {
    "q50_nse_shift": "q50_nse_delta_from_original",
    "q50_mae_shift": "q50_mae_delta_from_original",
    "mean_pinball_shift": "mean_pinball_delta_from_original",
    "q95_upper_miss_shift": "q95_upper_miss_rate_delta_from_original",
    "peak_q50_error_shift": "basin_p99_peak_q50_abs_error_delta_from_original",
}
EVENT_DELTAS = {
    "q95_event_pinball_shift": "event_pinball_q095_delta_from_original",
    "peak_q50_error_shift": "q50_abs_error_at_peak_delta_from_original",
}


def _basin_id(value: Any) -> str:
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text.zfill(8)


def _safe_median(values: pd.Series) -> float:
    numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
    numeric = numeric[np.isfinite(numeric)]
    return float(np.median(numeric)) if numeric.size else math.nan


def _safe_fraction_positive(values: pd.Series) -> float:
    numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
    numeric = numeric[np.isfinite(numeric)]
    return float(np.mean(numeric > 0.0)) if numeric.size else math.nan


def _read_camels_attributes(attribute_dir: Path) -> pd.DataFrame:
    name_path = attribute_dir / "camels_name.txt"
    topo_path = attribute_dir / "camels_topo.txt"
    if not name_path.exists():
        raise FileNotFoundError(f"Missing CAMELS HUC2 file: {name_path}")
    names = pd.read_csv(name_path, sep=";", dtype={"gauge_id": str, "huc_02": str})
    names["basin_id"] = names["gauge_id"].map(_basin_id)
    names["huc_02"] = names["huc_02"].astype(str).str.zfill(2)
    names["region"] = names["huc_02"].map(FENG_REGION_MAP)
    names["region_id"] = names["region"].str.extract(r"(\d+)").astype(float)
    if topo_path.exists():
        topo = pd.read_csv(topo_path, sep=";", dtype={"gauge_id": str})
        topo["basin_id"] = topo["gauge_id"].map(_basin_id)
        keep = ["basin_id"] + [col for col in ["gauge_lat", "gauge_lon"] if col in topo.columns]
        names = names.merge(topo[keep], on="basin_id", how="left")
    return names


def _assignment_for_outputs(input_dir: Path, attributes: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    per_basin = pd.read_csv(input_dir / "per_basin_metric_sensitivity.csv", dtype={"basin_id": str}, usecols=["basin_id"])
    basins = pd.DataFrame({"basin_id": sorted({_basin_id(value) for value in per_basin["basin_id"].dropna()})})
    assignments = basins.merge(attributes, on="basin_id", how="left")
    unassigned = sorted(assignments.loc[assignments["region"].isna(), "basin_id"].astype(str).tolist())
    return assignments, unassigned


def _write_basin_counts(assignments: pd.DataFrame, output_dir: Path) -> None:
    huc_rows = (
        assignments.groupby(["huc_02", "region"], dropna=False)["basin_id"]
        .nunique()
        .reset_index(name="n_basins")
    )
    huc_rows.insert(0, "level", "huc2")
    region_rows = assignments.groupby(["region"], dropna=False)["basin_id"].nunique().reset_index(name="n_basins")
    region_rows["huc_02"] = ""
    region_rows.insert(0, "level", "region")
    rows = pd.concat([huc_rows, region_rows[["level", "huc_02", "region", "n_basins"]]], ignore_index=True)
    rows["region_sort"] = rows["region"].map({region: idx for idx, region in enumerate(REGION_ORDER, start=1)})
    rows = rows.sort_values(["level", "region_sort", "huc_02"], na_position="last").drop(columns=["region_sort"])
    rows.to_csv(output_dir / "regional_basin_counts.csv", index=False)
    assignments.to_csv(output_dir / "regional_basin_assignments.csv", index=False)


def _with_assignments(df: pd.DataFrame, assignments: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["basin_id"] = df["basin_id"].map(_basin_id)
    return df.merge(assignments[["basin_id", "huc_02", "region"]], on="basin_id", how="left")


def _regional_metric_rows(per_basin: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["period", "scenario", "realization", "realization_id", "model", "run_label", "seed", "region"]
    rows: list[dict[str, Any]] = []
    for key, group in per_basin.groupby(group_cols, dropna=False):
        row = dict(zip(group_cols, key))
        row["summary_type"] = "realization"
        row["n_basins"] = int(group["basin_id"].nunique())
        for out_col, source_col in METRIC_DELTAS.items():
            if source_col in group:
                row[f"median_{out_col}"] = _safe_median(group[source_col])
        row["fraction_basins_q50_mae_worsens"] = _safe_fraction_positive(group.get("q50_mae_delta_from_original", pd.Series(dtype=float)))
        rows.append(row)
    realized = pd.DataFrame(rows)
    return pd.concat([realized, _stochastic_aggregate(realized)], ignore_index=True)


def _event_per_basin(event_df: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["period", "scenario", "realization", "realization_id", "model", "run_label", "seed", "region", "basin_id"]
    rows: list[dict[str, Any]] = []
    for key, group in event_df.groupby(group_cols, dropna=False):
        row = dict(zip(group_cols, key))
        for out_col, source_col in EVENT_DELTAS.items():
            if source_col in group:
                row[out_col] = _safe_median(group[source_col])
        rows.append(row)
    return pd.DataFrame(rows)


def _regional_event_rows(event_df: pd.DataFrame) -> pd.DataFrame:
    per_basin = _event_per_basin(event_df)
    group_cols = ["period", "scenario", "realization", "realization_id", "model", "run_label", "seed", "region"]
    rows: list[dict[str, Any]] = []
    for key, group in per_basin.groupby(group_cols, dropna=False):
        row = dict(zip(group_cols, key))
        row["summary_type"] = "realization"
        row["n_basins"] = int(group["basin_id"].nunique())
        row["median_q95_event_pinball_shift"] = _safe_median(group.get("q95_event_pinball_shift", pd.Series(dtype=float)))
        row["median_peak_q50_error_shift"] = _safe_median(group.get("peak_q50_error_shift", pd.Series(dtype=float)))
        row["fraction_basins_q95_event_pinball_worsens"] = _safe_fraction_positive(
            group.get("q95_event_pinball_shift", pd.Series(dtype=float))
        )
        row["fraction_basins_peak_q50_error_worsens"] = _safe_fraction_positive(
            group.get("peak_q50_error_shift", pd.Series(dtype=float))
        )
        rows.append(row)
    realized = pd.DataFrame(rows)
    return pd.concat([realized, _stochastic_aggregate(realized)], ignore_index=True)


def _stochastic_aggregate(realized: pd.DataFrame) -> pd.DataFrame:
    if realized.empty:
        return realized.copy()
    stochastic = realized[realized["scenario"].astype(str).str.contains("stochastic", case=False, na=False)]
    if stochastic.empty:
        return pd.DataFrame(columns=realized.columns)
    id_cols = ["period", "scenario", "model", "run_label", "seed", "region"]
    value_cols = [
        col for col in stochastic.columns
        if col.startswith("median_") or col.startswith("fraction_") or col == "n_basins"
    ]
    rows: list[dict[str, Any]] = []
    for key, group in stochastic.groupby(id_cols, dropna=False):
        row = dict(zip(id_cols, key))
        row["realization"] = "all"
        row["realization_id"] = "all"
        row["summary_type"] = "stochastic_aggregate"
        row["realization_count"] = int(group["realization"].nunique())
        for col in value_cols:
            values = pd.to_numeric(group[col], errors="coerce").to_numpy(dtype=np.float64)
            values = values[np.isfinite(values)]
            row[col] = float(np.mean(values)) if values.size else math.nan
            row[f"{col}_std"] = float(np.std(values, ddof=1)) if values.size > 1 else 0.0 if values.size == 1 else math.nan
        rows.append(row)
    aggregate = pd.DataFrame(rows)
    for col in realized.columns:
        if col not in aggregate:
            aggregate[col] = np.nan
    return aggregate[[col for col in aggregate.columns if col in set(realized.columns) | set(aggregate.columns)]]


def _merge_metric_and_event(metric_rows: pd.DataFrame, event_rows: pd.DataFrame) -> pd.DataFrame:
    keys = ["period", "scenario", "realization", "realization_id", "model", "run_label", "seed", "region", "summary_type"]
    event_keep = keys + [
        "median_q95_event_pinball_shift",
        "median_peak_q50_error_shift",
        "fraction_basins_q95_event_pinball_worsens",
        "fraction_basins_peak_q50_error_worsens",
    ]
    event_keep = [col for col in event_keep if col in event_rows]
    merged = metric_rows.merge(event_rows[event_keep], on=keys, how="left")
    if "median_peak_q50_error_shift_y" in merged:
        merged["median_peak_q50_error_shift"] = merged["median_peak_q50_error_shift_y"].combine_first(
            merged.get("median_peak_q50_error_shift_x")
        )
        merged = merged.drop(columns=[
            col for col in ("median_peak_q50_error_shift_x", "median_peak_q50_error_shift_y")
            if col in merged
        ])
    return merged


def _write_summary(
    path: Path,
    assignments: pd.DataFrame,
    unassigned: list[str],
    metric_rows: pd.DataFrame,
    event_rows: pd.DataFrame,
) -> None:
    region_counts = assignments.groupby("region", dropna=False)["basin_id"].nunique().reindex(REGION_ORDER)
    huc_counts = assignments.groupby("huc_02", dropna=False)["basin_id"].nunique().sort_index()
    lines = [
        "# Regional Rating-Curve Sensitivity Summary",
        "",
        "Region mapping: Region 1 = HUC 01,02; Region 2 = HUC 03,06; Region 3 = HUC 04,05,07; "
        "Region 4 = HUC 09,10; Region 5 = HUC 08,11,12,13; Region 6 = HUC 14,15,16,18; Region 7 = HUC 17.",
        "",
        f"Total basins: {assignments['basin_id'].nunique()}",
        f"HUC2 field found: data/camels_attributes_v2.0/camels_name.txt column huc_02",
        f"Unassigned basins: {len(unassigned)}" + (f" ({', '.join(unassigned)})" if unassigned else ""),
        "",
        "## Basin Counts By HUC2",
    ]
    for huc, count in huc_counts.items():
        lines.append(f"- HUC {huc}: {int(count)}")
    lines.extend(["", "## Basin Counts By Region"])
    for region, count in region_counts.items():
        lines.append(f"- {region}: {0 if math.isnan(count) else int(count)}")

    focus = event_rows[
        event_rows["summary_type"].eq("stochastic_aggregate") | ~event_rows["scenario"].astype(str).str.contains("stochastic")
    ]
    focus = focus[
        focus["model"].astype(str).eq("classicallstm_ensemble")
        & focus["period"].astype(str).eq("test")
        & focus["scenario"].astype(str).isin(["tail_amplify_50", "tail_stochastic_strong"])
    ]
    lines.extend(["", "## Test Event Highlights"])
    if focus.empty:
        lines.append("- No event highlight rows available.")
    else:
        for _, row in focus.sort_values(["scenario", "region"]).iterrows():
            lines.append(
                f"- {row['scenario']} {row['region']}: q95 event pinball shift "
                f"{row.get('median_q95_event_pinball_shift', math.nan):.3f}; peak q50 error shift "
                f"{row.get('median_peak_q50_error_shift', math.nan):.3f}"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("experiments/results/rating_curve_uncertainty/full_eval_ensemble"))
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/results/rating_curve_uncertainty/full_eval_ensemble"))
    parser.add_argument("--attribute-dir", type=Path, default=Path("data/camels_attributes_v2.0"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    attributes = _read_camels_attributes(args.attribute_dir)
    assignments, unassigned = _assignment_for_outputs(args.input_dir, attributes)
    _write_basin_counts(assignments, args.output_dir)
    if unassigned:
        print(f"warning: {len(unassigned)} unassigned basins", file=sys.stderr)

    per_basin = _with_assignments(pd.read_csv(args.input_dir / "per_basin_metric_sensitivity.csv", dtype={"basin_id": str}), assignments)
    event_df = _with_assignments(pd.read_csv(args.input_dir / "event_metric_sensitivity.csv", dtype={"basin_id": str}), assignments)
    per_basin = per_basin[per_basin["region"].notna()].copy()
    event_df = event_df[event_df["region"].notna()].copy()

    metric_rows = _regional_metric_rows(per_basin)
    event_rows = _regional_event_rows(event_df)
    combined_metric_rows = _merge_metric_and_event(metric_rows, event_rows)

    combined_metric_rows.to_csv(args.output_dir / "regional_metric_sensitivity_summary.csv", index=False)
    event_rows.to_csv(args.output_dir / "regional_event_sensitivity_summary.csv", index=False)
    _write_summary(args.output_dir / "regional_summary.md", assignments, unassigned, combined_metric_rows, event_rows)

    print(f"total_basins={assignments['basin_id'].nunique()}")
    print("basin_count_by_region=" + ";".join(
        f"{region}:{int(count)}" for region, count in assignments.groupby("region")["basin_id"].nunique().reindex(REGION_ORDER).fillna(0).items()
    ))
    print(f"unassigned_basins={len(unassigned)}")
    print(f"huc2_field={args.attribute_dir / 'camels_name.txt'}:huc_02")
    print(f"wrote={args.output_dir / 'regional_basin_counts.csv'}")
    print(f"wrote={args.output_dir / 'regional_metric_sensitivity_summary.csv'}")
    print(f"wrote={args.output_dir / 'regional_event_sensitivity_summary.csv'}")
    print(f"wrote={args.output_dir / 'regional_summary.md'}")


if __name__ == "__main__":
    main()
