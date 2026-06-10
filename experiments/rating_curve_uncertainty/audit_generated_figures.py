"""Audit generated rating-curve uncertainty figures for manuscript readability."""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


KNOWN_BAD_NAMES = {
    "ranking_changes_mean_pinball.pdf",
    "ranking_changes_mean_pinball.png",
    "ranking_changes_q50_mae.pdf",
    "ranking_changes_q50_mae.png",
    "ranking_changes_q50_nse.pdf",
    "ranking_changes_q50_nse.png",
}
PROBLEMATIC_PREFIXES = ("ranking_changes_",)
DATA_CSVS = [
    "ranking_changes.csv",
    "ranking_sensitivity.csv",
    "event_ranking_changes.csv",
    "metric_sensitivity_summary.csv",
    "event_sensitivity_summary.csv",
    "scenario_metric_summary.csv",
    "event_summary.csv",
]


@dataclass
class FigureRecord:
    path: Path
    relative_path: str
    suffix: str
    size_bytes: int
    width: int | None
    height: int | None
    aspect_ratio: float | None
    flagged: bool
    reasons: list[str]


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                columns.append(key)
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def png_dimensions(path: Path) -> tuple[int | None, int | None]:
    try:
        from PIL import Image

        with Image.open(path) as image:
            return int(image.width), int(image.height)
    except Exception:
        pass
    try:
        import matplotlib.image as mpimg

        image = mpimg.imread(path)
        return int(image.shape[1]), int(image.shape[0])
    except Exception:
        return None, None


def pdf_dimensions(path: Path) -> tuple[int | None, int | None]:
    try:
        import fitz

        doc = fitz.open(path)
        page = doc.load_page(0)
        pix = page.get_pixmap(matrix=fitz.Matrix(1.0, 1.0), alpha=False)
        width, height = int(pix.width), int(pix.height)
        doc.close()
        return width, height
    except Exception:
        return None, None


def data_checks(results_dir: Path) -> tuple[dict[str, Any], list[str], list[str]]:
    missing = [name for name in DATA_CSVS if not (results_dir / name).exists()]
    notes: list[str] = []
    stats: dict[str, Any] = {"missing_csvs": ";".join(missing)}

    ranking_rows = read_csv_rows(results_dir / "ranking_changes.csv")
    if ranking_rows:
        labels = {
            f"{row.get('period', '')} / {row.get('scenario', '')} / {row.get('realization', '')}"
            for row in ranking_rows
        }
        metric_counts: dict[str, int] = {}
        for row in ranking_rows:
            metric = row.get("metric", "")
            metric_counts[metric] = metric_counts.get(metric, 0) + 1
        max_metric_obs = max(metric_counts.values()) if metric_counts else 0
        stats["ranking_axis_category_count"] = len(labels)
        stats["ranking_max_metric_observations"] = max_metric_obs
        if len(labels) > 30:
            notes.append(f"ranking_changes has {len(labels)} period/scenario/realization categories")
        if max_metric_obs > 50:
            notes.append(f"metric-specific ranking movement plots have up to {max_metric_obs} observations")

    sensitivity_rows = read_csv_rows(results_dir / "ranking_sensitivity.csv")
    if sensitivity_rows:
        labels = {
            f"{row.get('period', '')} / {row.get('scenario', '')} / {row.get('metric', '')}"
            for row in sensitivity_rows
        }
        stats["ranking_sensitivity_category_count"] = len(labels)
        if len(labels) > 30:
            notes.append(f"ranking_sensitivity has {len(labels)} concatenated period/scenario/metric labels")

    event_rows = read_csv_rows(results_dir / "event_ranking_changes.csv")
    if event_rows:
        labels = {
            f"{row.get('period', '')} / {row.get('scenario', '')} / {row.get('metric', '')}"
            for row in event_rows
        }
        stats["event_ranking_category_count"] = len(labels)
        if len(labels) > 30:
            notes.append(f"event_ranking_changes has {len(labels)} concatenated period/scenario/metric labels")

    scenario_rows = read_csv_rows(results_dir / "scenario_metric_summary.csv")
    if scenario_rows:
        labels = {
            f"{row.get('period', '')} / {row.get('scenario', '')} / {row.get('run_label', '')}"
            for row in scenario_rows
        }
        stats["scenario_metric_label_count"] = len(labels)
        if len(labels) > 30:
            notes.append(f"scenario_metric_summary has {len(labels)} region/scenario/model combinations")

    return stats, notes, missing


def inspect_figure(path: Path, fig_dir: Path, data_notes: list[str]) -> FigureRecord:
    reasons: list[str] = []
    size = path.stat().st_size if path.exists() else 0
    if size <= 0:
        reasons.append("file missing or zero bytes")

    width: int | None = None
    height: int | None = None
    suffix = path.suffix.lower()
    if suffix == ".png":
        width, height = png_dimensions(path)
    elif suffix == ".pdf":
        width, height = pdf_dimensions(path)

    aspect: float | None = None
    if width and height:
        aspect = max(width / height, height / width)
        if aspect > 3.0:
            reasons.append(f"extreme aspect ratio {aspect:.2f}")
        if width < 600 or height < 400:
            reasons.append(f"suspiciously small rendered dimensions {width}x{height}")

    name = path.name
    if name in KNOWN_BAD_NAMES:
        reasons.append("known unreadable raw ranking movement plot")
    if name.startswith(PROBLEMATIC_PREFIXES) and "heatmap" not in name:
        reasons.append("raw ranking plot likely has too many categorical labels")
    if name == "ranking_change_heatmap.pdf" or name == "ranking_change_heatmap.png":
        if data_notes:
            reasons.append("ranking heatmap uses dense raw period/scenario/metric labels")
    if name.startswith("ranking") and data_notes:
        reasons.extend(data_notes)

    return FigureRecord(
        path=path,
        relative_path=str(path.relative_to(fig_dir)).replace("\\", "/"),
        suffix=suffix,
        size_bytes=size,
        width=width,
        height=height,
        aspect_ratio=aspect,
        flagged=bool(reasons),
        reasons=reasons,
    )


def write_report(
    output_dir: Path,
    rows: list[FigureRecord],
    data_stats: dict[str, Any],
    data_notes: list[str],
    missing_csvs: list[str],
) -> tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "figure_qc.csv"
    report_path = output_dir / "figure_qc_report.md"
    replace_path = output_dir / "figures_to_replace.txt"
    csv_rows = [
        {
            "figure": row.relative_path,
            "suffix": row.suffix,
            "size_bytes": row.size_bytes,
            "width": row.width if row.width is not None else "",
            "height": row.height if row.height is not None else "",
            "aspect_ratio": f"{row.aspect_ratio:.4f}" if row.aspect_ratio is not None else "",
            "flagged": row.flagged,
            "reasons": "; ".join(row.reasons),
        }
        for row in rows
    ]
    write_csv(csv_path, csv_rows)

    flagged = [row for row in rows if row.flagged]
    replace_path.write_text("\n".join(row.relative_path for row in flagged) + ("\n" if flagged else ""), encoding="utf-8")

    lines = [
        "# Generated Figure QC Report",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        f"- Figures audited: {len(rows)}",
        f"- Figures flagged: {len(flagged)}",
        f"- Missing input CSVs: {', '.join(missing_csvs) if missing_csvs else 'none'}",
        "",
        "## Data-Aware Checks",
        "",
    ]
    if data_stats:
        for key, value in data_stats.items():
            lines.append(f"- {key}: {value}")
    if data_notes:
        lines.extend(["", "Data-driven readability warnings:"])
        for note in data_notes:
            lines.append(f"- {note}")
    lines.extend(
        [
            "",
            "## Do Not Use These In Manuscript",
            "",
            "- `ranking_changes_mean_pinball.pdf`",
            "- `ranking_changes_q50_mae.pdf`",
            "- `ranking_changes_q50_nse.pdf`",
            "",
            "Reason: Too many long categorical labels; raw per-combination ranking movement plot is unreadable. Use aggregated ranking-change heatmap instead.",
            "",
            "## Flagged Figures",
            "",
        ]
    )
    if not flagged:
        lines.append("No figures were flagged.")
    else:
        lines.extend(["| Figure | Reasons |", "|---|---|"])
        for row in flagged:
            lines.append(f"| `{row.relative_path}` | {'; '.join(row.reasons)} |")
    lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path, csv_path, replace_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fig-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fig_dir = args.fig_dir.resolve()
    results_dir = args.results_dir.resolve()
    output_dir = args.output_dir.resolve()
    figure_paths = sorted(
        path for path in fig_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".png", ".pdf"}
    )
    data_stats, data_notes, missing_csvs = data_checks(results_dir)
    rows = [inspect_figure(path, fig_dir, data_notes) for path in figure_paths]
    report_path, csv_path, replace_path = write_report(output_dir, rows, data_stats, data_notes, missing_csvs)
    flagged = [row for row in rows if row.flagged]
    print(f"figures audited: {len(rows)}")
    print(f"figures flagged: {len(flagged)}")
    print(f"qc report: {report_path}")
    print(f"qc csv: {csv_path}")
    print(f"figures to replace: {replace_path}")
    if missing_csvs:
        print(f"missing input CSVs: {', '.join(missing_csvs)}")
    if flagged:
        print("flagged figures:")
        for row in flagged[:30]:
            print(f"  {row.relative_path}: {'; '.join(row.reasons)}")
        if len(flagged) > 30:
            print(f"  ... {len(flagged) - 30} more")


if __name__ == "__main__":
    main()
