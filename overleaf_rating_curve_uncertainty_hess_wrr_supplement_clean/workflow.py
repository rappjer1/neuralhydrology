from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle


TITLE = "High-Flow Target Uncertainty Alters Extreme-Event Streamflow Model Evaluation"
REPO_ROOT = Path(__file__).resolve().parents[1]
OVERLEAF_DIR = Path(__file__).resolve().parent
EXPERIMENT_FIG_DIR = (
    REPO_ROOT / "experiments" / "figures" / "rating_curve_uncertainty" / "multimodel_clean"
)

WORKFLOW_COLUMNS = [
    "Data basis",
    "Train models",
    "Prediction cache",
    "Target\nperturbation",
    "Evaluation\nsummaries",
]

WORKFLOW_ROWS = [
    {
        "label": "A. NeuralHydrology\nmain analysis",
        "facecolor": "#e9f1f7",
        "edgecolor": "#5d7488",
        "boxes": [
            "CAMELS-US\nNeuralHydrology loader",
            "CudaLSTM ensemble\nQuantile LSTM ensemble",
            "Basin-date predictions\npoint + quantile outputs",
            "High-flow QObs scenarios\nTraining-period thresholds",
            "Aggregate, reliability,\nevent, regional metrics",
        ],
    },
    {
        "label": "B. dMG-aligned\nrobustness benchmark",
        "facecolor": "#edf4ec",
        "edgecolor": "#6a7f64",
        "boxes": [
            "dMG-preprocessed\nCAMELS\nshared target rows",
            "dMG LSTM ensemble\ndHBV ensemble",
            "Basin-date predictions\ndeterministic outputs",
            "High-flow QObs scenarios\nCached-period thresholds",
            "Baseline and event\nsensitivity metrics",
        ],
    },
]


def find_active_overleaf_folder() -> Path:
    main_tex = OVERLEAF_DIR / "main.tex"
    if main_tex.exists() and TITLE in main_tex.read_text(encoding="utf-8", errors="ignore"):
        return OVERLEAF_DIR

    for candidate in sorted(REPO_ROOT.glob("overleaf*/main.tex")):
        if TITLE in candidate.read_text(encoding="utf-8", errors="ignore"):
            return candidate.parent
    raise RuntimeError(f"Could not find active Overleaf folder with title: {TITLE}")


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.grid": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def add_box(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    text: str,
    *,
    facecolor: str,
    edgecolor: str,
    fontsize: float = 8.6,
    linewidth: float = 1.2,
) -> None:
    box = Rectangle(
        (x, y),
        width,
        height,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
    )
    ax.add_patch(box)
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color="#1f2933",
        linespacing=1.12,
    )


def add_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    linewidth: float = 1.25,
    mutation_scale: float = 12,
) -> None:
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=linewidth,
        color="#4a4a4a",
        shrinkA=4,
        shrinkB=4,
    )
    ax.add_patch(arrow)


def save_figure(fig: plt.Figure, stem: str, *, active_overleaf: Path) -> list[Path]:
    output_dirs = [active_overleaf / "figures", EXPERIMENT_FIG_DIR]
    written: list[Path] = []
    for output_dir in output_dirs:
        output_dir.mkdir(parents=True, exist_ok=True)
        for suffix in ("pdf", "png"):
            path = output_dir / f"{stem}.{suffix}"
            fig.savefig(path, dpi=300, bbox_inches="tight")
            written.append(path)
    return written


def make_workflow(active_overleaf: Path) -> list[Path]:
    fig, ax = plt.subplots(figsize=(15.6, 5.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.grid(False)

    x_positions = [0.165, 0.335, 0.505, 0.675, 0.845]
    box_width = 0.148
    box_height = 0.19
    row_y = [0.59, 0.27]
    centers = [x + box_width / 2 for x in x_positions]

    for label, center in zip(WORKFLOW_COLUMNS, centers, strict=True):
        ax.text(
            center,
            0.86,
            label,
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color="#222222",
            linespacing=1.05,
        )

    divider_x = x_positions[2] + box_width + 0.014
    ax.plot([divider_x, divider_x], [0.22, 0.46], color="#777777", lw=1.05, ls=(0, (4, 3)))
    ax.plot([divider_x, divider_x], [0.55, 0.80], color="#777777", lw=1.05, ls=(0, (4, 3)))
    ax.text(
        divider_x - 0.006,
        0.775,
        "predictions\nfixed",
        ha="right",
        va="bottom",
        fontsize=8.3,
        color="#555555",
        linespacing=0.95,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4},
    )

    for row, y in zip(WORKFLOW_ROWS, row_y, strict=True):
        ax.text(
            x_positions[0] - 0.02,
            y + box_height / 2,
            row["label"],
            ha="right",
            va="center",
            fontsize=9.4,
            fontweight="bold",
            color="#222222",
            linespacing=1.13,
        )
        for x, text in zip(x_positions, row["boxes"], strict=True):
            add_box(
                ax,
                x,
                y,
                box_width,
                box_height,
                text,
                facecolor=row["facecolor"],
                edgecolor=row["edgecolor"],
                fontsize=8.25,
            )
        arrow_y = y + box_height / 2
        for index in range(len(x_positions) - 1):
            add_arrow(
                ax,
                (x_positions[index] + box_width, arrow_y),
                (x_positions[index + 1], arrow_y),
            )

    callout = Rectangle(
        (0.402, 0.465),
        0.455,
        0.105,
        facecolor="#f7f7f7",
        edgecolor="#7a7a7a",
        linewidth=1.0,
    )
    ax.add_patch(callout)
    ax.text(
        0.6295,
        0.5175,
        "Evaluation-only step:\ncached predictions stay fixed;\nobserved targets are perturbed.",
        ha="center",
        va="center",
        fontsize=8.7,
        color="#222222",
        linespacing=1.05,
    )

    written = save_figure(fig, "workflow_schematic", active_overleaf=active_overleaf)
    plt.close(fig)
    return written


def add_panel_pipeline(
    ax: plt.Axes,
    *,
    x0: float,
    width: float,
    title: str,
    boxes: list[str],
    facecolor: str,
    edgecolor: str,
) -> None:
    ax.text(
        x0 + width / 2,
        0.88,
        title,
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color="#222222",
    )

    box_width = width * 0.78
    box_height = 0.115
    box_x = x0 + (width - box_width) / 2
    ys = [0.72, 0.55, 0.38, 0.21]

    for y, text in zip(ys, boxes, strict=True):
        add_box(
            ax,
            box_x,
            y,
            box_width,
            box_height,
            text,
            facecolor=facecolor,
            edgecolor=edgecolor,
            fontsize=10.0,
        )

    arrow_x = x0 + width / 2
    for top_y, bottom_y in zip(ys[:-1], ys[1:], strict=True):
        add_arrow(
            ax,
            (arrow_x, top_y),
            (arrow_x, bottom_y + box_height),
            linewidth=1.2,
            mutation_scale=12,
        )


def make_model_family_comparison(active_overleaf: Path) -> list[Path]:
    fig, ax = plt.subplots(figsize=(10.8, 6.1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.grid(False)

    ax.text(
        0.5,
        0.965,
        "Model families used in the NeuralHydrology experiment block",
        ha="center",
        va="top",
        fontsize=16,
        fontweight="bold",
        color="#222222",
    )

    add_panel_pipeline(
        ax,
        x0=0.06,
        width=0.42,
        title="Standard CudaLSTM ensemble",
        boxes=[
            "Inputs\nmeteorological forcings\n+ basin attributes",
            "LSTM model\ndeterministic streamflow model",
            "Output\nsingle streamflow prediction",
            "Evaluation\nNSE, KGE, MAE, RMSE",
        ],
        facecolor="#e9f1f7",
        edgecolor="#5d7488",
    )

    add_panel_pipeline(
        ax,
        x0=0.52,
        width=0.42,
        title="Quantile LSTM ensemble",
        boxes=[
            "Inputs\nmeteorological forcings\n+ basin attributes",
            "LSTM model\nquantile streamflow model",
            "Output\nq05, q10, q50, q90, q95",
            "Evaluation\npinball loss, coverage,\nreliability, event pinball",
        ],
        facecolor="#edf4ec",
        edgecolor="#6a7f64",
    )

    ax.plot([0.5, 0.5], [0.16, 0.86], color="#c9c9c9", lw=1.0)

    note = (
        "Both model families are trained as 3-seed ensembles. The deterministic model provides point "
        "predictions; the quantile model provides predictive intervals and median forecasts."
    )
    ax.text(
        0.5,
        0.055,
        note,
        ha="center",
        va="center",
        fontsize=10.5,
        color="#333333",
        bbox={"facecolor": "#f7f7f7", "edgecolor": "#d0d0d0", "pad": 6.0},
    )

    written = save_figure(fig, "model_family_comparison", active_overleaf=active_overleaf)
    plt.close(fig)
    return written


def main() -> None:
    active_overleaf = find_active_overleaf_folder()
    setup_style()
    written = []
    written.extend(make_workflow(active_overleaf))
    written.extend(make_model_family_comparison(active_overleaf))

    print("Generated figure files:")
    for path in written:
        print(f"  {path} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
