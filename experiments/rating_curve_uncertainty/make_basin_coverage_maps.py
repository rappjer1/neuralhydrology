"""Create manuscript basin coverage maps and temporal split summaries.

This script documents that the current manuscript experiments use temporal
splits over a shared basin set rather than a spatial train/test holdout.
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

NH_BASIN_FILE = ROOT / "examples" / "06-Finetuning" / "531_basin_list.txt"
DMG_BASIN_FILE = ROOT / "data" / "external" / "dmg_camels" / "1-camels" / "531sub_id.txt"
NH_CONFIG = ROOT / "experiments" / "configs" / "standard_lstm" / "standard_cudalstm_camels_seed111.yml"
DMG_CONFIG = ROOT / "external" / "generic_deltamodel" / "example" / "conf" / "config_dhbv.yaml"

NH_CACHE_DIR = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "prediction_cache"
DMG_CACHE_DIR = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "prediction_cache_dmg_aligned_epoch20"
NH_EVAL_CACHE = NH_CACHE_DIR / "test__standard_cudalstm_ensemble__seedensemble.npz"
NH_VALIDATION_CACHE = NH_CACHE_DIR / "validation__standard_cudalstm_ensemble__seedensemble.npz"
DMG_EVAL_CACHE = DMG_CACHE_DIR / "dmg_simulation__dmg_lstm_ensemble__seedensemble.npz"

ATTR_DIR = ROOT / "data" / "camels_attributes_v2.0"
WBD_DIR = ROOT / "data" / "external" / "wbd_hu2"

RESULT_DIR = ROOT / "experiments" / "results" / "rating_curve_uncertainty"
FIGURE_DIR = ROOT / "experiments" / "figures" / "rating_curve_uncertainty" / "multimodel_clean"
OVERLEAF_FIGURE_DIR = ROOT / "overleaf_rating_curve_uncertainty_multimodel_clean" / "figures"


FENG_REGION_BY_HUC = {
    "01": "R1",
    "02": "R1",
    "03": "R2",
    "06": "R2",
    "04": "R3",
    "05": "R3",
    "07": "R3",
    "09": "R4",
    "10": "R4",
    "08": "R5",
    "11": "R5",
    "12": "R5",
    "13": "R5",
    "14": "R6",
    "15": "R6",
    "16": "R6",
    "18": "R6",
    "17": "R7",
}

REGION_LABELS = {
    "R1": "R1: HUC 01, 02",
    "R2": "R2: HUC 03, 06",
    "R3": "R3: HUC 04, 05, 07",
    "R4": "R4: HUC 09, 10",
    "R5": "R5: HUC 08, 11, 12, 13",
    "R6": "R6: HUC 14, 15, 16, 18",
    "R7": "R7: HUC 17",
}

MAP_COLORS = {
    "shared": "#2f6f8f",
    "nh_only": "#c56b37",
    "dmg_only": "#6a8f3a",
    "both": "#2f6f8f",
    "train_only": "#c56b37",
    "eval_only": "#6a8f3a",
}

REGION_COLORS = {
    "R1": "#4e79a7",
    "R2": "#f28e2b",
    "R3": "#59a14f",
    "R4": "#e15759",
    "R5": "#76b7b2",
    "R6": "#edc948",
    "R7": "#b07aa1",
}


@dataclass
class CacheSummary:
    path: Path
    basin_ids: set[str]
    sample_count: int
    date_start: str | None
    date_end: str | None


def normalize_basin_id(value: object) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    return text.zfill(8)


def read_line_basin_list(path: Path) -> set[str]:
    return {normalize_basin_id(line) for line in path.read_text().splitlines() if line.strip()}


def read_regex_basin_list(path: Path) -> set[str]:
    text = path.read_text()
    return {normalize_basin_id(match) for match in re.findall(r"\d+", text)}


def array_to_strings(values: np.ndarray) -> list[str]:
    out: list[str] = []
    for value in np.asarray(values).ravel():
        if isinstance(value, bytes):
            out.append(value.decode("utf-8"))
        else:
            out.append(str(value))
    return out


def load_cache_summary(path: Path) -> CacheSummary:
    if not path.exists():
        raise FileNotFoundError(f"Required cache not found: {path}")
    with np.load(path, allow_pickle=False) as cache:
        basin_ids = {normalize_basin_id(value) for value in cache["basin_id"]}
        dates = pd.to_datetime(array_to_strings(cache["date"]), errors="coerce")
        valid_dates = dates[~pd.isna(dates)]
        date_start = valid_dates.min().strftime("%Y-%m-%d") if len(valid_dates) else None
        date_end = valid_dates.max().strftime("%Y-%m-%d") if len(valid_dates) else None
        sample_count = int(cache["basin_id"].shape[0])
    return CacheSummary(path=path, basin_ids=basin_ids, sample_count=sample_count, date_start=date_start, date_end=date_end)


def parse_flat_config_dates(path: Path) -> dict[str, str]:
    dates: dict[str, str] = {}
    if not path.exists():
        return dates
    for raw_line in path.read_text().splitlines():
        line = raw_line.split("#", 1)[0].strip()
        match = re.match(r"([A-Za-z_]+_date):\s*[\"']?([^\"']+?)[\"']?$", line)
        if match:
            dates[match.group(1)] = normalize_config_date(match.group(2))
    return dates


def parse_nested_config_dates(path: Path) -> dict[str, str]:
    dates: dict[str, str] = {}
    if not path.exists():
        return dates
    section: str | None = None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        stripped = line.strip()
        if not stripped:
            continue
        section_match = re.match(r"^([A-Za-z_]+):\s*$", stripped)
        if section_match:
            section = section_match.group(1)
            continue
        if section in {"train", "test", "sim"}:
            date_match = re.match(r"^(start_time|end_time):\s*([0-9/:-]+)\s*$", stripped)
            if date_match:
                dates[f"{section}_{date_match.group(1)}"] = normalize_config_date(date_match.group(2))
    return dates


def normalize_config_date(value: str) -> str:
    value = value.strip()
    for fmt in ("%d/%m/%Y", "%Y/%m/%d", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, fmt).strftime("%Y-%m-%d")
        except ValueError:
            pass
    return value


def read_camels_attributes() -> pd.DataFrame:
    name_path = ATTR_DIR / "camels_name.txt"
    topo_path = ATTR_DIR / "camels_topo.txt"
    names = pd.read_csv(name_path, sep=";", dtype={"gauge_id": str})
    topo = pd.read_csv(topo_path, sep=";", dtype={"gauge_id": str})
    names["gauge_id"] = names["gauge_id"].map(normalize_basin_id)
    topo["gauge_id"] = topo["gauge_id"].map(normalize_basin_id)
    attrs = names.merge(topo, on="gauge_id", how="outer")

    lat_col = find_column(attrs, ["gauge_lat", "lat", "latitude"])
    lon_col = find_column(attrs, ["gauge_lon", "lon", "long", "longitude"])
    huc_col = find_column(attrs, ["huc_02", "huc2", "huc"])
    attrs = attrs.rename(columns={lat_col: "gauge_lat", lon_col: "gauge_lon", huc_col: "huc_02"})
    attrs["huc_02"] = attrs["huc_02"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(2)
    attrs["feng_region"] = attrs["huc_02"].map(FENG_REGION_BY_HUC)
    return attrs[["gauge_id", "huc_02", "feng_region", "gauge_lat", "gauge_lon"]]


def find_column(df: pd.DataFrame, candidates: list[str]) -> str:
    lower_lookup = {column.lower(): column for column in df.columns}
    for candidate in candidates:
        if candidate.lower() in lower_lookup:
            return lower_lookup[candidate.lower()]
    for column in df.columns:
        lower = column.lower()
        if any(candidate.lower() in lower for candidate in candidates):
            return column
    raise KeyError(f"Could not find any of these columns: {candidates}")


def build_basin_dataframe(
    nh_train: set[str],
    nh_eval: set[str],
    dmg_train: set[str],
    dmg_eval: set[str],
) -> pd.DataFrame:
    all_ids = sorted(nh_train | nh_eval | dmg_train | dmg_eval)
    df = pd.DataFrame({"basin_id": all_ids})
    attrs = read_camels_attributes().rename(columns={"gauge_id": "basin_id"})
    df = df.merge(attrs, on="basin_id", how="left")
    df["in_nh_train"] = df["basin_id"].isin(nh_train)
    df["in_nh_eval"] = df["basin_id"].isin(nh_eval)
    df["in_dmg_train"] = df["basin_id"].isin(dmg_train)
    df["in_dmg_eval"] = df["basin_id"].isin(dmg_eval)
    df["in_all_experiments"] = df[["in_nh_train", "in_nh_eval", "in_dmg_train", "in_dmg_eval"]].all(axis=1)
    return df


def load_wbd_hu2_background() -> tuple[object | None, str]:
    try:
        import geopandas as gpd
    except Exception as exc:  # pragma: no cover - depends on local environment
        return None, f"geopandas unavailable: {exc}"

    gpkg_paths = sorted(WBD_DIR.glob("WBD_*_HU2_GPKG.gpkg"))
    if not gpkg_paths:
        manifest_path = WBD_DIR / "download_manifest.csv"
        if manifest_path.exists():
            manifest = pd.read_csv(manifest_path)
            paths: list[Path] = []
            for raw_path in manifest.get("extracted_paths", []):
                for item in str(raw_path).split(";"):
                    candidate = ROOT / item
                    if candidate.suffix.lower() == ".gpkg" and candidate.exists():
                        paths.append(candidate)
            gpkg_paths = sorted(set(paths))
    if not gpkg_paths:
        return None, "WBD GPKG files not found; using lon/lat fallback."

    frames = []
    wanted_hucs = set(FENG_REGION_BY_HUC)
    try:
        for gpkg in gpkg_paths:
            match = re.search(r"WBD_(\d{2})_HU2", gpkg.name)
            if not match or match.group(1) not in wanted_hucs:
                continue
            frame = gpd.read_file(gpkg, layer="WBDHU2")
            frames.append(frame)
        if not frames:
            return None, "WBDHU2 layers not found; using lon/lat fallback."
        wbd = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=frames[0].crs)
        if wbd.crs is None:
            wbd = wbd.set_crs("EPSG:4269")
        wbd = wbd.to_crs("EPSG:5070")
        return wbd, f"WBD HU2 polygons loaded with geopandas from {len(frames)} files."
    except Exception as exc:  # pragma: no cover - depends on local WBD install
        return None, f"WBD/geopandas load failed: {exc}; using lon/lat fallback."


def maybe_project_points(df: pd.DataFrame, wbd: object | None):
    if wbd is None:
        return df
    try:
        import geopandas as gpd
    except Exception:
        return df
    points = gpd.GeoDataFrame(
        df.copy(),
        geometry=gpd.points_from_xy(df["gauge_lon"], df["gauge_lat"]),
        crs="EPSG:4326",
    )
    return points.to_crs("EPSG:5070")


def draw_background(ax, wbd: object | None, points) -> None:
    if wbd is not None and hasattr(wbd, "plot") and hasattr(points, "total_bounds"):
        wbd.plot(ax=ax, facecolor="#f5f5f3", edgecolor="#c9c9c9", linewidth=0.45, zorder=0)
        bounds = points.total_bounds
        x_pad = (bounds[2] - bounds[0]) * 0.08
        y_pad = (bounds[3] - bounds[1]) * 0.08
        ax.set_xlim(bounds[0] - x_pad, bounds[2] + x_pad)
        ax.set_ylim(bounds[1] - y_pad, bounds[3] + y_pad)
        ax.set_axis_off()
    else:
        ax.set_xlim(-126, -66)
        ax.set_ylim(24, 50)
        ax.set_xlabel("Longitude", fontsize=10)
        ax.set_ylabel("Latitude", fontsize=10)
        ax.tick_params(labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#d0d0d0")


def scatter_points(ax, points, mask: pd.Series, label: str, color: str, wbd: object | None) -> None:
    selected = points.loc[mask].copy()
    if selected.empty:
        return
    if wbd is not None and hasattr(selected, "geometry"):
        selected.plot(
            ax=ax,
            markersize=16,
            color=color,
            edgecolor="white",
            linewidth=0.25,
            alpha=0.88,
            label=label,
            zorder=2,
        )
    else:
        ax.scatter(
            selected["gauge_lon"],
            selected["gauge_lat"],
            s=18,
            color=color,
            edgecolors="white",
            linewidths=0.25,
            alpha=0.88,
            label=label,
            zorder=2,
        )


def save_figure(fig, name: str) -> list[Path]:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    OVERLEAF_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for suffix in (".pdf", ".png"):
        out_path = FIGURE_DIR / f"{name}{suffix}"
        kwargs = {"bbox_inches": "tight"}
        if suffix == ".png":
            kwargs["dpi"] = 300
        fig.savefig(out_path, **kwargs)
        written.append(out_path)
        overleaf_path = OVERLEAF_FIGURE_DIR / out_path.name
        shutil.copy2(out_path, overleaf_path)
        written.append(overleaf_path)
    plt.close(fig)
    return written


def plot_all_models_map(df: pd.DataFrame, wbd: object | None) -> list[Path]:
    map_df = df[df["in_nh_eval"] | df["in_dmg_eval"]].copy()
    points = maybe_project_points(map_df, wbd)
    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    draw_background(ax, wbd, points)

    shared = map_df["in_nh_eval"] & map_df["in_dmg_eval"]
    nh_only = map_df["in_nh_eval"] & ~map_df["in_dmg_eval"]
    dmg_only = ~map_df["in_nh_eval"] & map_df["in_dmg_eval"]
    scatter_points(ax, points, shared, "Shared by NH and dMG", MAP_COLORS["shared"], wbd)
    scatter_points(ax, points, nh_only, "NeuralHydrology only", MAP_COLORS["nh_only"], wbd)
    scatter_points(ax, points, dmg_only, "dMG only", MAP_COLORS["dmg_only"], wbd)

    ax.set_title("CAMELS Basin Coverage Across Experiment Blocks", fontsize=14, pad=12)
    if bool(shared.all()) and not nh_only.any() and not dmg_only.any():
        ax.text(
            0.02,
            0.04,
            "All mapped basins are shared by the NeuralHydrology and dMG-aligned blocks.",
            transform=ax.transAxes,
            fontsize=10,
            ha="left",
            va="bottom",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.95},
        )
    ax.legend(loc="lower left", fontsize=9, frameon=True, framealpha=0.95)
    return save_figure(fig, "basin_coverage_all_models_map")


def plot_train_eval_map(df: pd.DataFrame, wbd: object | None) -> list[Path]:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.3))
    panels = [
        ("NeuralHydrology main analysis", "in_nh_train", "in_nh_eval"),
        ("dMG-aligned robustness benchmark", "in_dmg_train", "in_dmg_eval"),
    ]
    legend_handles = {}
    for ax, (title, train_col, eval_col) in zip(axes, panels):
        panel_df = df[df[train_col] | df[eval_col]].copy()
        points = maybe_project_points(panel_df, wbd)
        draw_background(ax, wbd, points)
        both = panel_df[train_col] & panel_df[eval_col]
        train_only = panel_df[train_col] & ~panel_df[eval_col]
        eval_only = ~panel_df[train_col] & panel_df[eval_col]
        scatter_points(ax, points, both, "Train and evaluation basins", MAP_COLORS["both"], wbd)
        scatter_points(ax, points, train_only, "Train only", MAP_COLORS["train_only"], wbd)
        scatter_points(ax, points, eval_only, "Evaluation only", MAP_COLORS["eval_only"], wbd)
        ax.set_title(title, fontsize=12, pad=10)
        if bool(both.all()) and not train_only.any() and not eval_only.any():
            ax.text(
                0.03,
                0.06,
                "Temporal split;\nsame basin set",
                transform=ax.transAxes,
                fontsize=10,
                ha="left",
                va="bottom",
                bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.96},
            )
        for handle, label in zip(*ax.get_legend_handles_labels()):
            legend_handles[label] = handle
    fig.legend(
        legend_handles.values(),
        legend_handles.keys(),
        loc="lower center",
        ncol=3,
        fontsize=10,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle("Train and Evaluation Basin Sets", fontsize=15, y=0.98)
    fig.subplots_adjust(bottom=0.13, wspace=0.08)
    return save_figure(fig, "basin_train_eval_same_set_map")


def plot_regional_map(df: pd.DataFrame, wbd: object | None) -> list[Path]:
    map_df = df[df["in_nh_eval"] | df["in_dmg_eval"]].copy()
    points = maybe_project_points(map_df, wbd)
    fig, ax = plt.subplots(figsize=(9.0, 5.9))
    draw_background(ax, wbd, points)
    region_counts = map_df["feng_region"].value_counts().sort_index()
    for region in sorted(REGION_LABELS):
        mask = map_df["feng_region"] == region
        label = f"{REGION_LABELS[region]} ({int(region_counts.get(region, 0))})"
        scatter_points(ax, points, mask, label, REGION_COLORS[region], wbd)
    ax.set_title("Basin Coverage by Feng-Style HUC2 Region", fontsize=14, pad=12)
    ax.legend(loc="lower left", fontsize=8.4, frameon=True, framealpha=0.95)
    return save_figure(fig, "regional_basin_coverage_map")


def plot_timeline(nh_dates: dict[str, str], dmg_dates: dict[str, str]) -> list[Path]:
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    bars = [
        ("NeuralHydrology", "Validation", nh_dates.get("validation_start_date"), nh_dates.get("validation_end_date"), 3.2, "#86b6d8"),
        ("NeuralHydrology", "Test/evaluation", nh_dates.get("test_start_date"), nh_dates.get("test_end_date"), 2.85, "#4e79a7"),
        ("NeuralHydrology", "Training", nh_dates.get("train_start_date"), nh_dates.get("train_end_date"), 2.5, "#2f5f8f"),
        ("dMG-aligned", "Simulation warmup", dmg_dates.get("sim_start_time"), "1990-09-30", 1.25, "#b8b8b8"),
        ("dMG-aligned", "Post-warmup predictions", "1990-10-01", dmg_dates.get("sim_end_time"), 0.9, "#6a8f3a"),
        ("dMG-aligned", "Training", dmg_dates.get("train_start_time"), dmg_dates.get("train_end_time"), 0.55, "#3f6f2d"),
    ]
    for _, label, start, end, y, color in bars:
        if not start or not end:
            continue
        start_dt = mdates.date2num(pd.to_datetime(start))
        end_dt = mdates.date2num(pd.to_datetime(end))
        ax.broken_barh([(start_dt, end_dt - start_dt)], (y, 0.26), facecolors=color, edgecolors="white", linewidth=0.7)
        ax.text(start_dt + (end_dt - start_dt) / 2, y + 0.13, label, ha="center", va="center", fontsize=9, color="white" if color not in {"#b8b8b8"} else "#222222")

    ax.text(mdates.date2num(pd.to_datetime("1979-04-01")), 2.9, "NeuralHydrology\nmain analysis", ha="right", va="center", fontsize=10)
    ax.text(mdates.date2num(pd.to_datetime("1979-04-01")), 0.98, "dMG-aligned\nbenchmark", ha="right", va="center", fontsize=10)
    ax.set_ylim(0.25, 3.7)
    ax.set_xlim(pd.to_datetime("1979-10-01"), pd.to_datetime("2009-09-30"))
    ax.set_yticks([])
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.tick_params(axis="x", labelsize=9)
    for spine in ["left", "right", "top"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.set_title("Temporal Split Structure", fontsize=14, pad=14)
    ax.text(
        mdates.date2num(pd.to_datetime("1990-04-01")),
        0.32,
        "dMG reports predictions after a 365-day warmup.",
        fontsize=9,
        ha="center",
        va="bottom",
        color="#444444",
    )
    return save_figure(fig, "basin_temporal_split_timeline")


def bool_text(value: bool) -> str:
    return "yes" if value else "no"


def write_summary(
    df: pd.DataFrame,
    nh_train: set[str],
    nh_eval: set[str],
    dmg_train: set[str],
    dmg_eval: set[str],
    nh_eval_summary: CacheSummary,
    nh_validation_summary: CacheSummary | None,
    dmg_eval_summary: CacheSummary,
    nh_dates: dict[str, str],
    dmg_dates: dict[str, str],
    wbd_status: str,
) -> Path:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULT_DIR / "basin_coverage_summary.md"
    nh_train_eval_same = nh_train == nh_eval
    dmg_train_eval_same = dmg_train == dmg_eval
    nh_dmg_eval_same = nh_eval == dmg_eval
    shared_all = nh_train & nh_eval & dmg_train & dmg_eval
    missing_coords = df["gauge_lat"].isna() | df["gauge_lon"].isna()
    region_counts = df[df["in_all_experiments"]]["feng_region"].value_counts().sort_index()

    unresolved = []
    if missing_coords.any():
        unresolved.append(f"{int(missing_coords.sum())} basin rows are missing CAMELS coordinates.")
    if not nh_validation_summary:
        unresolved.append("NeuralHydrology validation cache was not found; validation dates come from config only.")
    if not unresolved:
        unresolved.append("None.")

    lines = [
        "# Basin Coverage Summary",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Basin Set Checks",
        "",
        f"- NeuralHydrology train basins: {len(nh_train)}",
        f"- NeuralHydrology evaluation basins: {len(nh_eval)}",
        f"- dMG train basins: {len(dmg_train)}",
        f"- dMG evaluation basins: {len(dmg_eval)}",
        f"- Shared across all four sets: {len(shared_all)}",
        f"- NeuralHydrology train/evaluation basin sets identical: {bool_text(nh_train_eval_same)}",
        f"- dMG train/evaluation basin sets identical: {bool_text(dmg_train_eval_same)}",
        f"- NeuralHydrology and dMG evaluation basin sets identical: {bool_text(nh_dmg_eval_same)}",
        "",
    ]
    if nh_train_eval_same and dmg_train_eval_same:
        lines.extend(
            [
                "Spatial train/test split not detected; using available basin list and cache basin IDs. "
                "Evaluation appears to use the same basin set with temporal splits.",
                "",
            ]
        )
    lines.extend(
        [
            "## Date Ranges",
            "",
            f"- NeuralHydrology training period from config: {nh_dates.get('train_start_date', 'unknown')} to {nh_dates.get('train_end_date', 'unknown')}",
            f"- NeuralHydrology validation period from config: {nh_dates.get('validation_start_date', 'unknown')} to {nh_dates.get('validation_end_date', 'unknown')}",
            f"- NeuralHydrology test period from config: {nh_dates.get('test_start_date', 'unknown')} to {nh_dates.get('test_end_date', 'unknown')}",
            f"- NeuralHydrology evaluation cache range: {nh_eval_summary.date_start} to {nh_eval_summary.date_end} ({nh_eval_summary.sample_count:,} samples)",
        ]
    )
    if nh_validation_summary:
        lines.append(
            f"- NeuralHydrology validation cache range: {nh_validation_summary.date_start} to {nh_validation_summary.date_end} ({nh_validation_summary.sample_count:,} samples)"
        )
    lines.extend(
        [
            f"- dMG training period from config: {dmg_dates.get('train_start_time', 'unknown')} to {dmg_dates.get('train_end_time', 'unknown')}",
            f"- dMG simulation/test period from config: {dmg_dates.get('sim_start_time', 'unknown')} to {dmg_dates.get('sim_end_time', 'unknown')}",
            f"- dMG post-warmup prediction cache range: {dmg_eval_summary.date_start} to {dmg_eval_summary.date_end} ({dmg_eval_summary.sample_count:,} samples)",
            "- dMG warmup: 365 days.",
            "",
            "## NH/dMG Differences",
            "",
            f"- Basins in NH evaluation but not dMG evaluation: {len(nh_eval - dmg_eval)}",
            f"- Basins in dMG evaluation but not NH evaluation: {len(dmg_eval - nh_eval)}",
            "",
            "## Feng-Style Region Counts",
            "",
        ]
    )
    for region in sorted(REGION_LABELS):
        lines.append(f"- {REGION_LABELS[region]}: {int(region_counts.get(region, 0))}")
    lines.extend(
        [
            "",
            "## Map Backend",
            "",
            f"- {wbd_status}",
            "",
            "## Unresolved Metadata",
            "",
        ]
    )
    lines.extend([f"- {item}" for item in unresolved])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def main() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    OVERLEAF_FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    nh_train = read_line_basin_list(NH_BASIN_FILE)
    dmg_train = read_regex_basin_list(DMG_BASIN_FILE)
    nh_eval_summary = load_cache_summary(NH_EVAL_CACHE)
    nh_validation_summary = load_cache_summary(NH_VALIDATION_CACHE) if NH_VALIDATION_CACHE.exists() else None
    dmg_eval_summary = load_cache_summary(DMG_EVAL_CACHE)
    nh_eval = nh_eval_summary.basin_ids
    dmg_eval = dmg_eval_summary.basin_ids

    nh_dates = parse_flat_config_dates(NH_CONFIG)
    dmg_dates = parse_nested_config_dates(DMG_CONFIG)

    basin_df = build_basin_dataframe(nh_train, nh_eval, dmg_train, dmg_eval)
    csv_path = RESULT_DIR / "basin_coverage_by_experiment.csv"
    basin_df.to_csv(csv_path, index=False)

    wbd, wbd_status = load_wbd_hu2_background()
    figure_paths: list[Path] = []
    figure_paths.extend(plot_all_models_map(basin_df, wbd))
    figure_paths.extend(plot_train_eval_map(basin_df, wbd))
    figure_paths.extend(plot_timeline(nh_dates, dmg_dates))
    figure_paths.extend(plot_regional_map(basin_df, wbd))

    report_path = write_summary(
        basin_df,
        nh_train,
        nh_eval,
        dmg_train,
        dmg_eval,
        nh_eval_summary,
        nh_validation_summary,
        dmg_eval_summary,
        nh_dates,
        dmg_dates,
        wbd_status,
    )

    print(f"wrote CSV: {csv_path}")
    print(f"wrote report: {report_path}")
    print(f"NH train/eval identical: {nh_train == nh_eval}")
    print(f"dMG train/eval identical: {dmg_train == dmg_eval}")
    print(f"NH/dMG eval identical: {nh_eval == dmg_eval}")
    print(f"NH evaluation range: {nh_eval_summary.date_start} to {nh_eval_summary.date_end}")
    print(f"dMG evaluation range: {dmg_eval_summary.date_start} to {dmg_eval_summary.date_end}")
    print(wbd_status)
    for path in figure_paths:
        print(f"wrote figure: {path}")


if __name__ == "__main__":
    main()
