"""Build the clean ensemble Overleaf package for rating-curve uncertainty."""

from __future__ import annotations

import csv
import shutil
import textwrap
import zipfile
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "overleaf_rating_curve_uncertainty_ensemble_clean"
ZIP_PATH = ROOT / "overleaf_rating_curve_uncertainty_ensemble_clean.zip"

RESULT_DIR = ROOT / "experiments" / "results" / "rating_curve_uncertainty" / "full_eval_ensemble"
FIG_DIR = ROOT / "experiments" / "figures" / "rating_curve_uncertainty" / "full_eval_ensemble"
REGIONAL_FIG_DIR = FIG_DIR / "regional"
STANDARD_FIG_DIR = ROOT / "experiments" / "figures" / "standard_lstm_static" / "test"

SCENARIOS = [
    "tail_flatten_20",
    "tail_amplify_20",
    "tail_amplify_50",
    "tail_stochastic_moderate",
    "tail_stochastic_strong",
]

SCENARIO_LABELS = {
    "tail_flatten_20": "Flatten 20",
    "tail_amplify_20": "Amplify 20",
    "tail_amplify_50": "Amplify 50",
    "tail_stochastic_moderate": "Stoch. moderate",
    "tail_stochastic_strong": "Stoch. strong",
}

REGION_HUCS = {
    "Region 1": "01, 02",
    "Region 2": "03, 06",
    "Region 3": "04, 05, 07",
    "Region 4": "09, 10",
    "Region 5": "08, 11, 12, 13",
    "Region 6": "14, 15, 16, 18",
    "Region 7": "17",
}


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(content).strip() + "\n", encoding="utf-8")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


def fmt(value: float) -> str:
    if abs(value) >= 10:
        return f"{value:.2f}"
    if abs(value) >= 1:
        return f"{value:.3f}"
    return f"{value:.4f}"


def copy_file(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def compose_pair(
    left_png: Path,
    right_png: Path,
    out_stem: str,
    left_title: str,
    right_title: str,
    figsize: tuple[float, float] = (7.2, 3.0),
) -> None:
    for src in (left_png, right_png):
        if not src.exists():
            raise FileNotFoundError(src)

    fig, axes = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)
    for ax, src, title in zip(axes, (left_png, right_png), (left_title, right_title)):
        ax.imshow(mpimg.imread(src))
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.savefig(OUT / "figures" / f"{out_stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / "figures" / f"{out_stem}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def metric_shift_table() -> None:
    aggregate = {
        (row["period"], row["scenario"], row["metric"]): float(row["median_delta"])
        for row in read_csv(RESULT_DIR / "metric_sensitivity_summary.csv")
    }
    event = {
        (row["period"], row["scenario"], row["metric"]): float(row["median_delta"])
        for row in read_csv(RESULT_DIR / "event_sensitivity_summary.csv")
    }
    rows = [
        ("$q_{50}$ NSE", aggregate, "q50_nse"),
        ("$q_{50}$ MAE", aggregate, "q50_mae"),
        ("Mean pinball", aggregate, "mean_pinball"),
        ("$q_{95}$ upper miss rate", aggregate, "q95_upper_miss_rate"),
        ("$q_{95}$ event pinball", event, "event_pinball_q095_mean"),
        ("Peak $q_{50}$ error", event, "q50_abs_error_at_peak_mean"),
    ]

    lines = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        "Metric & " + " & ".join(SCENARIO_LABELS[s] for s in SCENARIOS) + r" \\",
        r"\midrule",
    ]
    for label, source, metric in rows:
        values = [fmt(source[("test", scenario, metric)]) for scenario in SCENARIOS]
        lines.append(f"{label} & " + " & ".join(values) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    write_text(OUT / "tables" / "metric_shift_summary.tex", "\n".join(lines))


def regional_basin_counts_table() -> None:
    rows = [
        row
        for row in read_csv(RESULT_DIR / "regional_basin_counts.csv")
        if row["level"] == "region"
    ]
    rows.sort(key=lambda row: int(row["region"].split()[-1]))
    lines = [
        r"\begin{tabular}{llr}",
        r"\toprule",
        r"Region & HUC2 groups & Basins \\",
        r"\midrule",
    ]
    for row in rows:
        region = row["region"]
        lines.append(f"{region} & {REGION_HUCS[region]} & {int(float(row['n_basins']))} " + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    write_text(OUT / "tables" / "regional_basin_counts.tex", "\n".join(lines))


def regional_key_result_table() -> None:
    data = read_csv(RESULT_DIR / "regional_event_sensitivity_summary.csv")
    wanted = {
        "tail_amplify_50": "realization",
        "tail_stochastic_strong": "stochastic_aggregate",
    }
    index: dict[tuple[str, str], dict[str, str]] = {}
    for row in data:
        if row["period"] != "test":
            continue
        if row["model"] != "classicallstm_ensemble":
            continue
        if row["scenario"] not in wanted:
            continue
        if row["summary_type"] != wanted[row["scenario"]]:
            continue
        index[(row["region"], row["scenario"])] = row

    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        (
            r"Region & \multicolumn{2}{c}{Amplify 50} "
            r"& \multicolumn{2}{c}{Stoch. strong} \\"
        ),
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r" & $q_{95}$ event & peak $q_{50}$ & $q_{95}$ event & peak $q_{50}$ \\",
        r"\midrule",
    ]
    for region in sorted(REGION_HUCS, key=lambda name: int(name.split()[-1])):
        amp = index[(region, "tail_amplify_50")]
        stoch = index[(region, "tail_stochastic_strong")]
        lines.append(
            f"{region} & "
            f"{fmt(float(amp['median_q95_event_pinball_shift']))} & "
            f"{fmt(float(amp['median_peak_q50_error_shift']))} & "
            f"{fmt(float(stoch['median_q95_event_pinball_shift']))} & "
            f"{fmt(float(stoch['median_peak_q50_error_shift']))} "
            + r"\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    write_text(OUT / "tables" / "regional_key_result_summary.tex", "\n".join(lines))


def static_tables() -> None:
    write_text(
        OUT / "tables" / "scenario_summary.tex",
        r"""
        \begin{tabular}{lll}
        \toprule
        Scenario & Target operation & Purpose \\
        \midrule
        Original & Unmodified observed discharge & Reference evaluation target \\
        Flatten 20 & High-flow tail compressed by 20\% & Tests optimistic high-flow records \\
        Amplify 20 & High-flow tail increased by 20\% & Tests moderate high-flow underestimation \\
        Amplify 50 & High-flow tail increased by 50\% & Tests severe high-flow underestimation \\
        Stoch. moderate & Event-coherent stochastic tail perturbation & Tests plausible tail noise \\
        Stoch. strong & Larger event-coherent stochastic perturbation & Tests stronger tail noise \\
        \bottomrule
        \end{tabular}
        """,
    )
    write_text(
        OUT / "tables" / "model_summary.tex",
        r"""
        \begin{tabular}{lll}
        \toprule
        Ensemble & Forecast type & Role in analysis \\
        \midrule
        \texttt{standard\_cudalstm\_ensemble} & Deterministic median forecast & Point-metric reference model \\
        \texttt{classicallstm\_ensemble} & Quantile forecast at $q_{05}$, $q_{10}$, $q_{50}$, $q_{90}$, $q_{95}$ & Probabilistic reliability and event-loss model \\
        \bottomrule
        \end{tabular}
        """,
    )


def write_manuscript() -> None:
    write_text(
        OUT / "main.tex",
        r"""
        \documentclass[11pt]{article}
        \usepackage[margin=1in]{geometry}
        \usepackage{xcolor}
        \usepackage{graphicx}
        \usepackage{subcaption}
        \usepackage{booktabs}
        \usepackage{siunitx}
        \usepackage{amsmath}
        \usepackage{natbib}
        \usepackage{tikz}
        \usetikzlibrary{arrows.meta,positioning}
        \usepackage[colorlinks=true,linkcolor=blue,citecolor=blue,urlcolor=blue]{hyperref}
        \usepackage[capitalise,noabbrev]{cleveref}

        \graphicspath{{figures/}}
        \setlength{\parskip}{0.5em}
        \setlength{\parindent}{0pt}

        \title{Rating-Curve Target Uncertainty in Ensemble Neural Streamflow Evaluation}
        \author{}
        \date{}

        \begin{document}
        \maketitle

        \begin{abstract}
        Streamflow benchmarks usually treat observed discharge as fixed, even though the discharge record is inferred from stage--discharge rating curves and is most uncertain during high-flow events. We evaluate how high-flow target perturbations change deterministic and probabilistic ensemble scores without retraining models or rerunning inference. Using CAMELS-US basins, two neural streamflow ensembles, and cached predictions, we perturb only the observed target under deterministic tail compression, deterministic tail amplification, and event-coherent stochastic scenarios. Aggregate scores, reliability diagnostics, event losses, and regional summaries show that high-flow target uncertainty can materially change metric magnitudes and event-level conclusions, especially for peak-flow error and upper-tail pinball loss. The analysis frames rating-curve uncertainty as an evaluation uncertainty problem: model predictions are held fixed while the target definition is varied.
        \end{abstract}

        \input{sections/01_introduction}
        \input{sections/02_methods}
        \input{sections/03_experimental_design}
        \input{sections/04_results}
        \input{sections/05_discussion}
        \input{sections/06_conclusion}

        \bibliographystyle{plainnat}
        \bibliography{references}
        \end{document}
        """,
    )
    write_text(
        OUT / "sections" / "01_introduction.tex",
        r"""
        \section{Introduction}

        Neural rainfall--runoff models are commonly compared against observed discharge records from national hydrologic data sets. These records are not direct measurements of discharge at every time step. Gauge height is converted to discharge through a stage--discharge relation, and high-flow discharge often depends on sparse measurements and extrapolation \citep{usgsStreamflowMeasurement,mcmillan2010impacts}. As a result, the target used to score a model can be least certain in exactly the flow regime where flood-relevant errors matter most.

        Most benchmark studies treat the observed target as fixed and focus on model architecture, loss functions, and training data \citep{newman2015development,addor2017camels,kratzert2019towards}. That choice is practical, but it leaves a separate evaluation question unresolved: if high-flow observations are perturbed within a structured rating-curve uncertainty experiment, how much do the reported metrics move?

        This manuscript isolates that question. We hold model predictions fixed, perturb only the observed target, and recompute aggregate, probabilistic, event-level, and regional metrics. The scope is deliberately narrow: the experiment does not claim that one model family solves rating-curve uncertainty. It asks which reported conclusions are sensitive to plausible high-flow target changes.
        """,
    )
    write_text(
        OUT / "sections" / "02_methods.tex",
        r"""
        \section{Methods}

        \subsection{Cached-Target Evaluation}

        \Cref{fig:workflow} summarizes the workflow. Trained ensemble predictions are read from cache. The original observed discharge is then transformed into perturbed target series for each scenario. Metrics are recomputed against each target while predictions remain unchanged. This design keeps the analysis focused on evaluation uncertainty rather than training variability.

        \begin{figure}[t]
        \centering
        \begin{tikzpicture}[
            node distance=1.35cm and 1.3cm,
            box/.style={draw, rounded corners=2pt, align=center, minimum width=2.9cm, minimum height=0.9cm},
            arrow/.style={-{Latex[length=2.4mm]}, thick}
        ]
        \node[box] (pred) {Cached ensemble\\predictions};
        \node[box, right=of pred] (target) {Observed target\\series};
        \node[box, right=of target] (perturb) {High-flow target\\perturbations};
        \node[box, below=of perturb] (events) {Basin $p_{99}$\\event masks};
        \node[box, left=of events] (score) {Metric\\recomputation};
        \node[box, left=of score] (summary) {Aggregate and\\regional summaries};
        \draw[arrow] (pred) -- (score);
        \draw[arrow] (target) -- (perturb);
        \draw[arrow] (perturb) -- (events);
        \draw[arrow] (events) -- (score);
        \draw[arrow] (score) -- (summary);
        \end{tikzpicture}
        \caption{Cached evaluation workflow. Model predictions are fixed; only the observed target changes across rating-curve perturbation scenarios.}
        \label{fig:workflow}
        \end{figure}

        \subsection{Ensemble Forecasts}

        Let $\hat{q}_{\tau,b,t,s}$ be the predicted quantile for basin $b$, time $t$, quantile level $\tau$, and seed $s$. The ensemble quantile is the arithmetic average
        \begin{equation}
            \hat{q}_{\tau,b,t}^{ens} = \frac{1}{S}\sum_{s=1}^{S}\hat{q}_{\tau,b,t,s}.
        \end{equation}
        For deterministic forecasts, the same averaging is applied to the predicted median discharge. The deterministic ensemble is scored with point metrics, while the quantile ensemble is scored with median-flow metrics, pinball loss \citep{koenker1978regression}, interval coverage, and event losses.

        \subsection{High-Flow Target Perturbations}

        For each basin, high-flow events are defined using the basin-specific 99th percentile threshold $u_b$ from the original target period. Non-event targets are held fixed. Deterministic scenarios apply a monotone tail transformation above $u_b$: a 20\% tail compression, a 20\% tail amplification, or a 50\% tail amplification. Stochastic scenarios apply event-coherent perturbations to the high-flow tail, with moderate and strong settings controlling perturbation spread. Perturbed targets and event masks are shared across all model caches for the same period, scenario, and realization.
        """,
    )
    write_text(
        OUT / "sections" / "03_experimental_design.tex",
        r"""
        \section{Experimental Design}

        \subsection{Data and Models}

        The analysis uses CAMELS-US basins and attributes \citep{newman2015development,addor2017camels}. The manuscript reports the test-period summaries where a single period is shown. Two ensemble prediction sets are included: a deterministic CudaLSTM ensemble and a probabilistic ClassicalLSTM quantile ensemble.

        \begin{table}[t]
        \centering
        \caption{Model caches included in the clean ensemble analysis.}
        \label{tab:models}
        \input{tables/model_summary.tex}
        \end{table}

        \begin{table}[t]
        \centering
        \caption{Target perturbation scenarios.}
        \label{tab:scenarios}
        \input{tables/scenario_summary.tex}
        \end{table}

        \subsection{Metrics}

        Aggregate metrics include median-basin $q_{50}$ NSE, $q_{50}$ MAE, mean pinball loss, and $q_{95}$ upper miss rate. Event metrics are computed on basin $p_{99}$ high-flow events and include $q_{95}$ event pinball loss and absolute $q_{50}$ error at peak flow. Regional summaries group basins by HUC2-derived regions and report median metric shifts within each region.

        \begin{figure}[t]
        \centering
        \includegraphics[width=0.72\linewidth]{standard_lstm_sanity_cdf.pdf}
        \caption{Sanity check for the deterministic standard LSTM ensemble: test-period distribution of basin NSE values from the cached prediction set.}
        \label{fig:sanity}
        \end{figure}
        """,
    )
    write_text(
        OUT / "sections" / "04_results.tex",
        r"""
        \section{Results}

        \subsection{Target Perturbation Behavior}

        The perturbation audit confirms that non-event flows remain unchanged while the high-flow tail is systematically compressed, amplified, or stochastically varied. \Cref{fig:perturbation} shows an example hydrograph perturbation and the distribution of scenario multipliers by percentile.

        \begin{figure}[t]
        \centering
        \includegraphics[width=0.96\linewidth]{perturbation_behavior.pdf}
        \caption{High-flow target perturbation behavior. Left: example hydrograph under a tail-amplification scenario. Right: multiplier distribution by flow percentile across scenarios.}
        \label{fig:perturbation}
        \end{figure}

        \subsection{Aggregate Metric Sensitivity}

        Aggregate metrics shift in the direction implied by the target perturbation. Tail flattening generally makes high flows easier to match, while tail amplification increases median-flow error and probabilistic loss. The strongest deterministic amplification produces the largest changes. The stochastic scenarios produce smaller median shifts, but their event-level effects remain visible.

        \begin{figure}[t]
        \centering
        \includegraphics[width=0.96\linewidth]{aggregate_metric_sensitivity.pdf}
        \caption{Aggregate metric-shift sensitivity for the test period. The panels show per-basin metric shifts under high-flow target perturbations.}
        \label{fig:aggregate_sensitivity}
        \end{figure}

        \begin{table}[t]
        \centering
        \caption{Test-period median metric shift by scenario. Values are perturbed-target metric minus original-target metric. Metrics use their native units, so values should be compared within rows.}
        \label{tab:metric_shift_summary}
        \resizebox{\linewidth}{!}{\input{tables/metric_shift_summary.tex}}
        \end{table}

        \subsection{Event Metric Sensitivity}

        Event-level metrics are more sensitive than aggregate metrics because the perturbations are concentrated on basin $p_{99}$ events. Peak $q_{50}$ error and $q_{95}$ event pinball loss increase sharply under 50\% tail amplification, indicating that high-flow target uncertainty can affect conclusions about flood-relevant performance even when the model predictions are unchanged.

        \begin{figure}[t]
        \centering
        \includegraphics[width=0.96\linewidth]{event_metric_sensitivity.pdf}
        \caption{Event-level sensitivity under high-flow target perturbations. Left: absolute $q_{50}$ error at event peak. Right: $q_{95}$ event pinball loss.}
        \label{fig:event_sensitivity}
        \end{figure}

        \subsection{Reliability and Metric-Shift Summary}

        Reliability curves move under amplified targets because the same predictive intervals are compared against larger high-flow observations. The paired reliability and metric-shift heatmap in \Cref{fig:reliability_shift} emphasizes that the main finding is a change in metric magnitude under target perturbation, not a new training result.

        \begin{figure}[t]
        \centering
        \includegraphics[width=0.96\linewidth]{reliability_metric_shift_summary.pdf}
        \caption{Reliability and metric-shift sensitivity under high-flow target perturbations. Left: reliability under original and perturbed test targets. Right: median metric shifts by scenario, centered at zero.}
        \label{fig:reliability_shift}
        \end{figure}

        \subsection{Regional Sensitivity}

        Regional summaries reveal that high-flow target perturbations are not spatially uniform. Basins are assigned to seven HUC2-derived regions (\Cref{tab:regional_counts,fig:regional_map}). The Pacific Northwest group (Region 7) has the largest median event shifts under 50\% tail amplification, while several interior and southeastern regions show smaller but still positive event shifts.

        \begin{table}[t]
        \centering
        \caption{Regional basin counts used for the HUC2-derived summaries.}
        \label{tab:regional_counts}
        \input{tables/regional_basin_counts.tex}
        \end{table}

        \begin{figure}[t]
        \centering
        \includegraphics[width=0.92\linewidth]{feng_style_huc2_regions_map.pdf}
        \caption{HUC2-derived regional grouping used for spatial sensitivity summaries.}
        \label{fig:regional_map}
        \end{figure}

        \begin{figure}[t]
        \centering
        \begin{subfigure}{0.49\linewidth}
        \centering
        \includegraphics[width=\linewidth]{regional_heatmap_q95_event_pinball_shift.pdf}
        \caption{$q_{95}$ event pinball shift}
        \end{subfigure}
        \begin{subfigure}{0.49\linewidth}
        \centering
        \includegraphics[width=\linewidth]{regional_heatmap_peak_q50_error_shift.pdf}
        \caption{Peak $q_{50}$ error shift}
        \end{subfigure}
        \caption{Regional heatmaps of test-period event metric shifts under high-flow target perturbations. Values are perturbed-target metric minus original-target metric.}
        \label{fig:regional_heatmaps}
        \end{figure}

        \begin{table}[t]
        \centering
        \caption{Regional event metric highlights for the quantile ensemble on the test period. Values are median shifts relative to the original target.}
        \label{tab:regional_key_results}
        \input{tables/regional_key_result_summary.tex}
        \end{table}
        """,
    )
    write_text(
        OUT / "sections" / "05_discussion.tex",
        r"""
        \section{Discussion}

        The clean two-model ensemble setting is best interpreted through metric shifts rather than model ranking changes. The deterministic and probabilistic ensembles do not share all metrics, and event-tail losses are meaningful only for the quantile forecast. As a result, rank-order robustness is less informative here than the magnitude and direction of metric changes under shared target perturbations.

        The regional results also show why a single aggregate number can hide practical sensitivity. Tail amplification raises event losses in every region, but the increase is much larger in some regions than others. That pattern is consistent with the premise that high-flow rating-curve uncertainty affects flood-relevant evaluation most strongly where the evaluated events are large relative to the local target distribution.

        The analysis has three main limitations. First, the perturbations are stylized and do not replace site-specific rating-curve uncertainty estimates. Second, the experiment holds predictions fixed and therefore does not evaluate how training with uncertain targets would affect learned parameters. Third, the regional grouping is intentionally coarse, so the maps should be read as an exploratory spatial summary rather than a basin-level attribution study.
        """,
    )
    write_text(
        OUT / "sections" / "06_conclusion.tex",
        r"""
        \section{Conclusion}

        High-flow target uncertainty can change reported streamflow evaluation metrics even when model predictions are unchanged. In the ensemble cached-evaluation experiment, deterministic tail amplification produces the largest shifts, while event-coherent stochastic perturbations still affect event-level metrics. The main implication is that metric magnitudes and event-level conclusions can shift under plausible high-flow target perturbations. Reporting such sensitivity alongside standard model scores gives a clearer account of what is learned from discharge benchmarks whose highest flows depend on rating-curve extrapolation.
        """,
    )


def write_references() -> None:
    write_text(
        OUT / "references.bib",
        r"""
        @article{newman2015development,
          title={Development of a large-sample watershed-scale hydrometeorological dataset for the contiguous {USA}: dataset characteristics and assessment of regional variability in hydrologic model performance},
          author={Newman, Andrew J. and Clark, Martyn P. and Sampson, Kevin and Wood, Andrew and Hay, Lauren E. and Bock, Andrew and Viger, Roland J. and Blodgett, David and Brekke, Levi and Arnold, Jeffrey R. and Hopson, Thomas and Duan, Qingyun},
          journal={Hydrology and Earth System Sciences},
          volume={19},
          number={1},
          pages={209--223},
          year={2015}
        }

        @article{addor2017camels,
          title={The {CAMELS} data set: catchment attributes and meteorology for large-sample studies},
          author={Addor, Nans and Newman, Andrew J. and Mizukami, Naoki and Clark, Martyn P.},
          journal={Hydrology and Earth System Sciences},
          volume={21},
          number={10},
          pages={5293--5313},
          year={2017}
        }

        @article{kratzert2019towards,
          title={Towards learning universal, regional, and local hydrological behaviors via machine learning applied to large-sample datasets},
          author={Kratzert, Frederik and Klotz, Daniel and Shalev, Guy and Klambauer, Guenter and Hochreiter, Sepp and Nearing, Grey},
          journal={Hydrology and Earth System Sciences},
          volume={23},
          number={12},
          pages={5089--5110},
          year={2019}
        }

        @article{koenker1978regression,
          title={Regression quantiles},
          author={Koenker, Roger and Bassett, Gilbert},
          journal={Econometrica},
          volume={46},
          number={1},
          pages={33--50},
          year={1978}
        }

        @article{mcmillan2010impacts,
          title={Impacts of uncertain river flow data on rainfall-runoff model calibration and discharge predictions},
          author={McMillan, Hilary and Freer, Jim and Pappenberger, Florian and Krueger, Tobias and Clark, Martyn},
          journal={Hydrological Processes},
          volume={24},
          number={10},
          pages={1270--1284},
          year={2010}
        }

        @misc{usgsStreamflowMeasurement,
          author={{U.S. Geological Survey}},
          title={How streamflow is measured},
          year={2024},
          url={https://www.usgs.gov/special-topics/water-science-school/science/how-streamflow-measured},
          note={Accessed 2026-06-06}
        }
        """,
    )


def write_readme_and_zip_builder() -> None:
    write_text(
        OUT / "README.md",
        r"""
        # Rating-Curve Target Uncertainty Ensemble Manuscript

        This folder is a standalone Overleaf package for the clean ensemble manuscript. It contains LaTeX source, bibliography, selected figures, small LaTeX tables, and a zip builder.

        Included model caches are summarized as `standard_cudalstm_ensemble` and `classicallstm_ensemble`. Result values come from `experiments/results/rating_curve_uncertainty/full_eval_ensemble/`; figure assets come from `experiments/figures/rating_curve_uncertainty/full_eval_ensemble/`.

        The workflow schematic is drawn directly in TikZ inside `sections/02_methods.tex`.

        To rebuild the upload archive from inside this directory:

        ```powershell
        python build_overleaf_zip.py
        ```
        """,
    )
    write_text(
        OUT / "build_overleaf_zip.py",
        r"""
        from pathlib import Path
        import zipfile

        ROOT = Path(__file__).resolve().parent
        ZIP_PATH = ROOT.with_suffix(".zip")

        EXCLUDED_SUFFIXES = {
            ".aux",
            ".bbl",
            ".blg",
            ".fls",
            ".fdb_latexmk",
            ".log",
            ".out",
            ".synctex.gz",
            ".toc",
            ".csv",
            ".npz",
            ".gpkg",
            ".zip",
            ".pt",
            ".pth",
            ".pkl",
        }
        EXCLUDED_DIRS = {"__pycache__", "data", "runs", "checkpoints", "target_cache"}

        def excluded(path: Path) -> bool:
            rel_parts = set(path.relative_to(ROOT).parts)
            if rel_parts & EXCLUDED_DIRS:
                return True
            name = path.name
            if name == ZIP_PATH.name:
                return True
            return any(name.endswith(suffix) for suffix in EXCLUDED_SUFFIXES)

        with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(ROOT.rglob("*")):
                if path.is_file() and not excluded(path):
                    zf.write(path, path.relative_to(ROOT))

        print(f"Wrote {ZIP_PATH}")
        """,
    )


def copy_and_compose_figures() -> None:
    figure_out = OUT / "figures"
    figure_out.mkdir(parents=True, exist_ok=True)

    copy_file(
        STANDARD_FIG_DIR / "cdf_standard_lstm_nse.pdf",
        figure_out / "standard_lstm_sanity_cdf.pdf",
    )
    copy_file(
        STANDARD_FIG_DIR / "cdf_standard_lstm_nse.png",
        figure_out / "standard_lstm_sanity_cdf.png",
    )
    copy_file(
        REGIONAL_FIG_DIR / "feng_style_huc2_regions_map.pdf",
        figure_out / "feng_style_huc2_regions_map.pdf",
    )
    copy_file(
        REGIONAL_FIG_DIR / "feng_style_huc2_regions_map.png",
        figure_out / "feng_style_huc2_regions_map.png",
    )
    copy_file(
        REGIONAL_FIG_DIR / "regional_heatmap_peak_q50_error_shift.pdf",
        figure_out / "regional_heatmap_peak_q50_error_shift.pdf",
    )
    copy_file(
        REGIONAL_FIG_DIR / "regional_heatmap_q95_event_pinball_shift.pdf",
        figure_out / "regional_heatmap_q95_event_pinball_shift.pdf",
    )

    compose_pair(
        FIG_DIR / "hydrograph_examples" / "hydrograph_tail_amplify_20_01022500.png",
        FIG_DIR / "perturbation" / "scenario_multiplier_distribution_by_percentile.png",
        "perturbation_behavior",
        "(a) Example high-flow target",
        "(b) Scenario multipliers",
    )
    compose_pair(
        FIG_DIR / "metric_shift_cdfs" / "cdf_per_basin_shift_q50_nse.png",
        FIG_DIR / "metric_shift_cdfs" / "cdf_per_basin_shift_mean_pinball.png",
        "aggregate_metric_sensitivity",
        "(a) Median NSE shift",
        "(b) Mean pinball shift",
    )
    compose_pair(
        FIG_DIR / "event_cdfs" / "cdf_event_q50_abs_error_at_peak.png",
        FIG_DIR / "event_cdfs" / "cdf_event_event_pinball_q095.png",
        "event_metric_sensitivity",
        "(a) Peak median error",
        "(b) Upper-tail event pinball",
    )
    compose_pair(
        FIG_DIR / "clean_overleaf" / "reliability_under_perturbation.png",
        FIG_DIR / "clean_overleaf" / "metric_shift_sensitivity_heatmap.png",
        "reliability_metric_shift_summary",
        "(a) Reliability",
        "(b) Metric shifts",
        figsize=(7.2, 3.2),
    )


def build_zip() -> None:
    excluded_suffixes = {
        ".aux",
        ".bbl",
        ".blg",
        ".fls",
        ".fdb_latexmk",
        ".log",
        ".out",
        ".synctex.gz",
        ".toc",
        ".csv",
        ".npz",
        ".gpkg",
        ".zip",
        ".pt",
        ".pth",
        ".pkl",
    }
    excluded_dirs = {"__pycache__", "data", "runs", "checkpoints", "target_cache"}
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(OUT.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(OUT)
            if set(rel.parts) & excluded_dirs:
                continue
            if any(path.name.endswith(suffix) for suffix in excluded_suffixes):
                continue
            zf.write(path, rel)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sections").mkdir(exist_ok=True)
    (OUT / "tables").mkdir(exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)

    write_manuscript()
    write_references()
    write_readme_and_zip_builder()
    static_tables()
    metric_shift_table()
    regional_basin_counts_table()
    regional_key_result_table()
    copy_and_compose_figures()
    build_zip()

    print(f"Wrote package: {OUT}")
    print(f"Wrote archive: {ZIP_PATH}")


if __name__ == "__main__":
    main()
