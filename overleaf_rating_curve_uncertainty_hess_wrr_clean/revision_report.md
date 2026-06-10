# HESS/WRR revision report

## Completed changes

- Created `overleaf_rating_curve_uncertainty_hess_wrr_clean/` as a separate manuscript copy.
- Reframed the manuscript around high-flow observed-target sensitivity, not calibrated rating-curve uncertainty quantification.
- Updated the title and abstract.
- Rewrote Introduction, Methods, Experimental Design, Results, Discussion, and Conclusion.
- Reduced main-text emphasis on ranking changes and leave-one-region-out diagnostics.
- Kept the NeuralHydrology ensemble block as the main analysis and the dMG-aligned 20-epoch LSTM/dHBV block as a secondary robustness check.
- Added explicit threshold-basis language for NeuralHydrology and dMG caches.
- Added the dMG epoch20 versus epoch50 sufficiency note without implying seeds 222/333 were continued to 50 epochs.
- Added `supplement/supplement.tex` for provenance, leave-one-region-out, ranking, and dMG detail figures.
- Added `README_HESS_WRR_REVISION.md` with internal provenance notes.

## Main-text figure policy

Main text retains only figures needed for the central sensitivity argument: workflow, perturbation behavior, aggregate sensitivity, event sensitivity, reliability summary, regional heatmaps, and dMG perturbation sensitivity. Raw ranking figures and leave-one-region-out details are supplementary.

## Citation audit

The existing bibliography includes CAMELS, NeuralHydrology/LSTM, quantile regression, USGS streamflow measurement, and a hydrometric uncertainty reference. Additional hydrometric references should be verified before submission rather than added from memory.

## Validation notes

Source searches were run after editing to check for removed topics, raw unreadable ranking figures, raw cache identifiers, old benchmark-overclaim wording, and table values with more than two decimal places. No manuscript-source hits remained for excluded model-family content, raw ranking figures, or raw NeuralHydrology cache identifiers.

Main-text figure references were checked against the copied figure directory. The active main-text figures are:

- `workflow_schematic.pdf`
- `perturbation_behavior.pdf`
- `aggregate_metric_sensitivity.pdf`
- `event_metric_sensitivity.pdf`
- `reliability_metric_shift_summary.pdf`
- `regional_heatmaps_combined.pdf`
- `dmg_perturbation_sensitivity.pdf`

Local LaTeX compilation was not run in this session because LaTeX executable checks hit a sandbox spawn error. The source keeps `\usepackage[section]{placeins}`, section-level `\FloatBarrier` commands, and `\clearpage` before the bibliography.
