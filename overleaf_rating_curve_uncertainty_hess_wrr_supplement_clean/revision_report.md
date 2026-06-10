# HESS/WRR supplement-clean revision report

## 1. Changed files

- `main.tex`
- `sections/01_introduction.tex`
- `sections/02_methods.tex`
- `sections/04_results.tex`
- `sections/05_discussion.tex`
- `sections/06_conclusion.tex`
- `supplement/supplement.tex`
- `supplement/sections/s1_methods.tex`
- `supplement/sections/s2_provenance.tex`
- `supplement/sections/s3_neuralhydrology_diagnostics.tex`
- `supplement/sections/s4_dmg_details.tex`
- `supplement/sections/s5_region_holdout.tex`
- `supplement/sections/s6_ranking_audit.tex`
- `supplement/sections/s7_extended_tables.tex`
- `supplement/tables/cache_schema.tex`
- `supplement/tables/model_cache_provenance.tex`
- `supplement/tables/threshold_source_metadata.tex`
- `supplement/tables/perturbation_parameters.tex`
- `supplement/tables/regional_basin_counts.tex`
- `supplement/tables/regional_event_highlights.tex`
- `supplement/tables/dmg_baseline_by_seed.tex`
- `supplement/tables/dmg_sufficiency_summary.tex`
- `supplement/tables/region_holdout_cache_validation.tex`
- `supplement/figures/dmg_epoch20_vs_epoch50_baseline.pdf`
- `supplement/figures/dmg_epoch20_vs_epoch50_baseline.png`
- `supplement/figures/dmg_epoch20_vs_epoch50_sensitivity.pdf`
- `supplement/figures/dmg_epoch20_vs_epoch50_sensitivity.png`

## 2. Main manuscript sections revised

- Methods expanded to include evaluation-delta, ensemble, pinball, coverage, upper-miss, reliability, event-definition, and perturbation equations.
- Results shortened to the main sensitivity sequence: perturbation behavior, NeuralHydrology sensitivity, regional heterogeneity, dMG robustness check, and synthesis.
- Discussion reframed around magnitude of event response relative to aggregate scores.
- Conclusion rewritten around target-sensitivity checks for extreme-event evaluation.

## 3. Supplement sections created

- S1 Supplementary methods and implementation details
- S2 Experiment provenance
- S3 Additional NeuralHydrology diagnostics
- S4 dMG-aligned robustness details
- S5 Leave-one-region-out diagnostic
- S6 Ranking-change audit
- S7 Extended tables

## 4. Main figures retained

- `workflow_schematic.pdf`
- `perturbation_behavior.pdf`
- `aggregate_metric_sensitivity.pdf`
- `event_metric_sensitivity.pdf`
- `reliability_metric_shift_summary.pdf`
- `regional_heatmaps_combined.pdf`
- `dmg_perturbation_sensitivity.pdf`

## 5. Figures moved to supplement

- `basin_train_eval_same_set_map.pdf`
- `basin_temporal_split_timeline.pdf`
- `standard_lstm_sanity_cdf.pdf`
- `feng_style_huc2_regions_map.pdf`
- `dmg_baseline_performance.pdf`
- `dmg_lstm_vs_dhbv_nse_cdf.pdf`
- `region_holdout_baseline_nse_by_region.pdf`
- `region_holdout_event_sensitivity_summary.pdf`
- `region_holdout_metric_shift_heatmap_peak_error.pdf`
- `region_holdout_metric_shift_heatmap_q50_nse.pdf`
- `region_holdout_ranking_change_by_region_scenario.pdf`
- `dmg_epoch20_vs_epoch50_baseline.pdf`
- `dmg_epoch20_vs_epoch50_sensitivity.pdf`

## 6. Figures deleted or suppressed

- Raw rank-movement plots with long categorical axes are not used.
- Raw ranking heatmaps with long region/scenario/metric labels are not used.
- The crowded dMG multiplier boxplot is not used.

## 7. Main tables retained

- Experiment blocks and interpretation caveats.
- Threshold basis.
- High-flow target perturbation scenarios.
- NeuralHydrology metric-shift table.
- dMG baseline metrics table.
- dMG perturbation sensitivity table.

## 8. Tables moved to supplement

- Prediction cache schema.
- Model/cache provenance.
- Threshold-source metadata.
- Perturbation parameters.
- Regional basin counts.
- Regional event metric highlights.
- dMG baseline metrics by seed and ensemble.
- dMG epoch20-vs-epoch50 sufficiency summary.
- Leave-one-region-out cache validation summary.

## 9. Methods equations added

- Evaluation-only metric delta: `Delta M = M(f, perturbed target) - M(f, original target)`.
- Deterministic ensemble mean.
- Quantile ensemble mean.
- Pinball loss.
- Interval coverage.
- Upper miss rate.
- Reliability definition.
- Basin-p99 event peak-error definition.
- Deterministic log-space target perturbation.
- Event-coherent stochastic log-space target perturbation.

## 10. References added or TODO-flagged

Existing bibliography contains Newman, Addor, Kratzert, Koenker/Bassett, McMillan 2010, and USGS streamflow measurement. The following reference topics are TODO-flagged in `references.bib` and should be verified before submission if cited: Coxon, Kiang, McMahon/Peel, McMillan 2018 review material, Westerberg, Feng, and Frame.

## 11. Source-search results

Main manuscript source was searched for the requested overclaim phrases, raw cache model identifiers, raw ranking figure identifiers, and over-precise exemplar values. No matches remained in `main.tex`, `sections/`, or `tables/` after revision.

## 12. Compile status

Local LaTeX compilation was not run because `pdflatex`, `latexmk`, and `tectonic` were not found on the PATH. Both `main.tex` and `supplement/supplement.tex` include `\clearpage` before bibliography, and both use `placeins` barriers before references.

## 13. Manual checks still needed

- Compile `main.tex` and `supplement/supplement.tex` in Overleaf.
- Verify all supplement figure paths resolve in Overleaf.
- Confirm whether additional hydrometric citations should be added after metadata verification.
- Confirm that the supplement length and figure count are acceptable for the target journal.
