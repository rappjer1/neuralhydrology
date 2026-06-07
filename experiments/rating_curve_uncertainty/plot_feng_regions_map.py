from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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


def _basin_id(value: Any) -> str:
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text.zfill(8)


def _find_huc_col(columns: list[str]) -> str | None:
    normalized = {col.lower().replace("_", ""): col for col in columns}
    for key in ("huc2", "huc02", "hu2"):
        if key in normalized:
            return normalized[key]
    for col in columns:
        if "huc" in col.lower() and "2" in col:
            return col
    return None


def _filename_huc2(path: Path) -> str | None:
    match = re.search(r"(?:^|_)(\d{2})(?:_|$)", path.stem)
    return match.group(1) if match else None


def _read_layers(path: Path) -> list[str | None]:
    try:
        import fiona

        return list(fiona.listlayers(path))
    except Exception:
        return [None]


def _load_wbd(wbd_dir: Path):
    try:
        import geopandas as gpd
        import pandas as pd
    except Exception as exc:
        print(f"map skipped: geopandas stack unavailable: {exc}")
        return None

    gpkg_paths = sorted(wbd_dir.rglob("*.gpkg"))
    if not gpkg_paths:
        print(f"map skipped: no GeoPackage files found under {wbd_dir}")
        return None

    frames = []
    for path in gpkg_paths:
        layers = _read_layers(path)
        preferred = sorted(layers, key=lambda value: 0 if value and "hu2" in value.lower() else 1)
        for layer in preferred:
            try:
                frame = gpd.read_file(path, layer=layer) if layer else gpd.read_file(path)
            except Exception:
                continue
            if frame.empty:
                continue
            huc_col = _find_huc_col(list(frame.columns))
            if huc_col is not None:
                frame["huc_02"] = frame[huc_col].astype(str).str.extract(r"(\d{2})")[0]
            else:
                frame["huc_02"] = _filename_huc2(path)
            frame = frame[frame["huc_02"].isin(FENG_REGION_MAP)].copy()
            if not frame.empty:
                frames.append(frame[["huc_02", "geometry"]])
                break
    if not frames:
        print(f"map skipped: no readable WBD HU2 polygons with mapped HUC2 codes under {wbd_dir}")
        return None
    return gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=frames[0].crs)


def _load_points(attribute_dir: Path, input_dir: Path):
    try:
        import geopandas as gpd
    except Exception:
        return None
    topo_path = attribute_dir / "camels_topo.txt"
    assignments_path = input_dir / "regional_basin_assignments.csv"
    if not topo_path.exists() or not assignments_path.exists():
        return None
    topo = pd.read_csv(topo_path, sep=";", dtype={"gauge_id": str})
    topo["basin_id"] = topo["gauge_id"].map(_basin_id)
    assignments = pd.read_csv(assignments_path, dtype={"basin_id": str})
    assignments["basin_id"] = assignments["basin_id"].map(_basin_id)
    merged = topo.merge(assignments[["basin_id", "region"]], on="basin_id", how="inner")
    if merged.empty or "gauge_lon" not in merged or "gauge_lat" not in merged:
        return None
    return gpd.GeoDataFrame(
        merged,
        geometry=gpd.points_from_xy(merged["gauge_lon"], merged["gauge_lat"]),
        crs="EPSG:4326",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wbd-dir", type=Path, default=Path("data/external/wbd_hu2"))
    parser.add_argument("--input-dir", type=Path, default=Path("experiments/results/rating_curve_uncertainty/full_eval_ensemble"))
    parser.add_argument("--fig-dir", type=Path, default=Path("experiments/figures/rating_curve_uncertainty/full_eval_ensemble/regional"))
    parser.add_argument("--attribute-dir", type=Path, default=Path("data/camels_attributes_v2.0"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    wbd = _load_wbd(args.wbd_dir)
    if wbd is None:
        return
    try:
        import geopandas as gpd
    except Exception as exc:
        print(f"map skipped: geopandas stack unavailable: {exc}")
        return
    wbd["region"] = wbd["huc_02"].map(FENG_REGION_MAP)
    dissolved = wbd.dissolve(by="region", as_index=False)
    dissolved["region"] = pd.Categorical(dissolved["region"], categories=REGION_ORDER, ordered=True)
    dissolved = dissolved.sort_values("region")
    try:
        dissolved = dissolved.to_crs("EPSG:5070")
    except Exception as exc:
        print(f"map skipped: could not project WBD polygons to EPSG:5070: {exc}")
        return

    points = _load_points(args.attribute_dir, args.input_dir)
    if points is not None:
        points = points.to_crs(dissolved.crs)

    args.fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.0, 5.8))
    dissolved.plot(column="region", ax=ax, categorical=True, legend=True, edgecolor="0.25", linewidth=0.7, alpha=0.82)
    if points is not None and not points.empty:
        points.plot(ax=ax, color="black", markersize=4, alpha=0.45)
    for _, row in dissolved.iterrows():
        point = row.geometry.representative_point()
        ax.text(point.x, point.y, str(row["region"]).replace("Region ", "R"), ha="center", va="center", fontsize=9)
    ax.set_title("Feng-style 7-region HUC2 grouping")
    ax.set_axis_off()
    fig.tight_layout()
    png = args.fig_dir / "feng_style_huc2_regions_map.png"
    pdf = args.fig_dir / "feng_style_huc2_regions_map.pdf"
    fig.savefig(png, dpi=220)
    fig.savefig(pdf)
    plt.close(fig)
    print(f"wrote map: {png}")
    print(f"wrote map: {pdf}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"map skipped: {exc}", file=sys.stderr)
