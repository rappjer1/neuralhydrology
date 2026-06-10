"""Build leave-one-Feng-region-out basin lists for CAMELS-US."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
CANONICAL_BASIN_FILE = ROOT / "examples" / "06-Finetuning" / "531_basin_list.txt"
CAMELS_NAME_FILE = ROOT / "data" / "camels_attributes_v2.0" / "camels_name.txt"
OUTPUT_DIR = ROOT / "experiments" / "basin_lists" / "region_holdout"
RESULT_DIR = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "region_holdout"

REGION_HUCS = {
    1: ["01", "02"],
    2: ["03", "06"],
    3: ["04", "05", "07"],
    4: ["09", "10"],
    5: ["08", "11", "12", "13"],
    6: ["14", "15", "16", "18"],
    7: ["17"],
}
EXPECTED_COUNTS = {
    1: 92,
    2: 95,
    3: 93,
    4: 51,
    5: 68,
    6: 60,
    7: 72,
}


def normalize_basin_id(value: object) -> str:
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    return text.zfill(8)


def read_canonical_basins(path: Path = CANONICAL_BASIN_FILE) -> list[str]:
    basins = [normalize_basin_id(line) for line in path.read_text().splitlines() if line.strip()]
    if len(basins) != len(set(basins)):
        raise ValueError(f"Duplicate basin IDs found in {path}")
    return basins


def read_huc_lookup(path: Path = CAMELS_NAME_FILE) -> dict[str, str]:
    df = pd.read_csv(path, sep=";", dtype={"gauge_id": str, "huc_02": str})
    if "gauge_id" not in df.columns or "huc_02" not in df.columns:
        raise KeyError(f"{path} must contain gauge_id and huc_02 columns")
    df["gauge_id"] = df["gauge_id"].map(normalize_basin_id)
    df["huc_02"] = df["huc_02"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(2)
    return dict(zip(df["gauge_id"], df["huc_02"], strict=False))


def region_for_huc(huc_02: str) -> int | None:
    for region, hucs in REGION_HUCS.items():
        if huc_02 in hucs:
            return region
    return None


def write_basin_file(path: Path, basins: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(basins) + "\n", encoding="utf-8")


def write_counts_csv(rows: list[dict[str, object]]) -> Path:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULT_DIR / "region_holdout_basin_counts.csv"
    columns = [
        "region",
        "huc_02",
        "train_count",
        "heldout_count",
        "total_count",
        "expected_heldout_count",
        "matches_expected",
        "train_file",
        "heldout_file",
    ]
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_summary(rows: list[dict[str, object]], unassigned: list[str], count_path: Path) -> Path:
    path = RESULT_DIR / "region_holdout_basin_summary.md"
    lines = [
        "# Region Holdout Basin Summary",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "This setup creates leave-one-Feng-region-out basin lists from the canonical 531-basin CAMELS-US list.",
        "",
        "## Validation",
        "",
        f"- Canonical basin count: {sum(int(row['heldout_count']) for row in rows)}",
        f"- Unassigned basins: {len(unassigned)}",
        f"- Count table: `{count_path.relative_to(ROOT)}`",
        "",
        "## Region Counts",
        "",
        "| Held-out region | HUC2 groups | Train basins | Held-out basins | Expected | Match |",
        "|---:|---|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['region']} | {row['huc_02']} | {row['train_count']} | {row['heldout_count']} | "
            f"{row['expected_heldout_count']} | {row['matches_expected']} |"
        )
    lines.extend(
        [
            "",
            "Each fold uses all basins outside the held-out region for training and validation. "
            "The held-out region is reserved for test/evaluation only.",
            "",
        ]
    )
    if unassigned:
        lines.append("## Unassigned Basins")
        lines.append("")
        lines.extend(f"- {basin}" for basin in unassigned)
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    basins = read_canonical_basins()
    huc_lookup = read_huc_lookup()
    basin_regions: dict[str, int] = {}
    unassigned = []
    for basin in basins:
        huc = huc_lookup.get(basin)
        region = region_for_huc(huc or "")
        if region is None:
            unassigned.append(basin)
        else:
            basin_regions[basin] = region
    if unassigned:
        raise ValueError(f"Unassigned canonical basins: {unassigned}")

    assigned_once = len(basin_regions) == len(basins)
    if not assigned_once:
        raise ValueError("Not all canonical basins were assigned exactly once")

    rows: list[dict[str, object]] = []
    for region in sorted(REGION_HUCS):
        heldout = [basin for basin in basins if basin_regions[basin] == region]
        train = [basin for basin in basins if basin_regions[basin] != region]
        if set(train) & set(heldout):
            raise ValueError(f"Train/heldout overlap in region {region}")
        if len(train) + len(heldout) != len(basins):
            raise ValueError(f"Region {region} train + heldout does not equal canonical basin count")
        expected = EXPECTED_COUNTS[region]
        if len(heldout) != expected:
            raise ValueError(f"Region {region} count {len(heldout)} does not match expected {expected}")

        train_path = OUTPUT_DIR / f"region{region}_train_basins.txt"
        heldout_path = OUTPUT_DIR / f"region{region}_heldout_basins.txt"
        metadata_path = OUTPUT_DIR / f"region{region}_metadata.json"
        write_basin_file(train_path, train)
        write_basin_file(heldout_path, heldout)
        metadata = {
            "region": region,
            "huc_02": REGION_HUCS[region],
            "canonical_basin_file": str(CANONICAL_BASIN_FILE.relative_to(ROOT)),
            "train_basin_file": str(train_path.relative_to(ROOT)),
            "heldout_basin_file": str(heldout_path.relative_to(ROOT)),
            "train_count": len(train),
            "heldout_count": len(heldout),
            "total_count": len(basins),
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        rows.append(
            {
                "region": region,
                "huc_02": ",".join(REGION_HUCS[region]),
                "train_count": len(train),
                "heldout_count": len(heldout),
                "total_count": len(basins),
                "expected_heldout_count": expected,
                "matches_expected": len(heldout) == expected,
                "train_file": str(train_path.relative_to(ROOT)),
                "heldout_file": str(heldout_path.relative_to(ROOT)),
            }
        )

    count_path = write_counts_csv(rows)
    summary_path = write_summary(rows, unassigned, count_path)
    print(f"wrote basin lists: {OUTPUT_DIR}")
    print(f"wrote counts: {count_path}")
    print(f"wrote summary: {summary_path}")
    for row in rows:
        print(f"region {row['region']}: train={row['train_count']} heldout={row['heldout_count']}")


if __name__ == "__main__":
    main()
