# Major Review Estimand Audit Summary

## Source Map

| manuscript object | authoritative source | code path | statistical unit |
|---|---|---|---|
| Table 3 / current main shift table | `full_eval_ensemble/metric_sensitivity_summary.csv` and `full_eval_ensemble/event_sensitivity_summary.csv` | `audit_perturbation_sensitivity.py:508-511`; `regenerate_manuscript_figures.py:477-501` | median over model-realization summary deltas; stochastic rows keep five realizations |
| Figure 3 | `full_eval_ensemble/per_basin_metric_sensitivity.csv`; manuscript QC `figure_axis_audit.csv` | `regenerate_manuscript_figures.py:383-427`; QC collapse documented in `manuscript_figure_qc/figure_axis_audit.csv` | one basin-model-scenario value after stochastic median collapse |
| Figure 4 | `full_eval_ensemble/event_metric_sensitivity.csv`; manuscript QC `figure_axis_audit.csv` | `regenerate_manuscript_figures.py:430-474`; QC collapse documented in `manuscript_figure_qc/figure_axis_audit.csv` | one basin-model-scenario value after within-basin event averaging and stochastic median collapse |
| Figure 5 | same metric and event summary files as Table 3 | `regenerate_manuscript_figures.py:477-571` | summary median deltas, not basin-level CDF rows |
| Table 4 / regional scaling diagnostic | manuscript `sections/03_results.tex:116-134`; analysis context correlation/scaling outputs | `manuscript_revision_context/sensitivity_driver_correlations.csv` and regional event summaries | descriptive regional medians and Spearman associations |
| Table 6 / dMG perturbation shifts | `full_eval_dmg_aligned_epoch20/metric_sensitivity_summary.csv` and `event_sensitivity_summary.csv` | `regenerate_manuscript_figures.py:719-760` | median over dMG model-realization summary deltas |
| Figure 7 / dMG sensitivity | `full_eval_dmg_aligned_epoch20/metric_sensitivity_deltas.csv` and `event_sensitivity_deltas.csv` | `regenerate_manuscript_figures.py:575-638` | plotted per-model median shifts for selected metrics/scenarios |
| Regional correlations | `manuscript_revision_context/sensitivity_driver_correlations.csv` plus manuscript analysis context copy | `regional_summaries.py:123-200` for regional summaries; downstream correlation files are descriptive | basin-level or regional descriptive associations, not causal model estimates |
| Stochastic realization summaries | `full_eval_ensemble/stochastic_realization_summary.csv` | `evaluate_observation_uncertainty_from_cache.py:1026-1048` controls five-realization scoring; summaries group by scenario/realization/metric | scenario-realization summaries pooled across models for pooled metrics |

## Findings

1. Figure 3B uses denominator 5310 because the displayed population includes both `standard_cudalstm_ensemble` and `classicallstm_ensemble` after basin-model-scenario collapse. The quantile-only denominator is 2655. This is an inappropriate deterministic-model-row inclusion caused by the Figure 3 mean-pinball model filter, not just a copied annotation.
2. Deterministic and quantile central predictions are pooled in q0.50 NSE, q0.50 MAE, and peak q0.50 error summaries and CDF panels whenever both models are in the model filter.
3. Current Table 3 values are pooled across models for: q0.50 NSE, q0.50 MAE, Mean pinball, Peak q0.50 error. They are medians over model-realization summary deltas, not medians of basin-level rows.
4. Table 3/Figure 5 q0.95 upper miss rate and q0.95 event pinball are quantile-model only.
5. Event masks use Q0.99 original-observation events for evaluation, with fixed start/end and fixed peak day across scenarios and models. Q0.95 events are used only inside stochastic perturbation construction.
6. Epsilon is 1.0e-6. Stochastic perturbations use normal basin and event log-amplitude draws, SHA256-derived NumPy RNG seeds, one shared basin effect, and independent event effects.
7. Identical stochastic targets are shared across models through `target_cache`; scoring jobs read the same target array for each period/scenario/realization.
8. Stochastic realizations in current full-eval output: {'tail_flatten_20': 1, 'tail_amplify_20': 1, 'tail_amplify_50': 1, 'tail_stochastic_moderate': 5, 'tail_stochastic_strong': 5}. The YAML declares 20, but the current scored output contains five test realizations for each stochastic scenario.
9. Missing model-configuration inventory fields across config rows: framework_version=54; normalization=51; warmup=48; checkpoint_selection=42; validation_period=6.
10. Safe figure regeneration is blocked until the Figure 3B model filter is corrected, the plotting code is aligned with the manuscript QC collapse from raw rows to basin-model-scenario rows, and Table 3/Figure 5 labels or source summaries are revised to avoid unlabelled model pooling.

## Output Files

- `experiments/results/rating_curve_uncertainty/major_review_qc/audit/estimand_population_audit.csv`
- `experiments/results/rating_curve_uncertainty/major_review_qc/audit/figure_population_trace.csv`
- `experiments/results/rating_curve_uncertainty/major_review_qc/audit/event_definition_audit.md`
- `experiments/results/rating_curve_uncertainty/major_review_qc/audit/perturbation_reproducibility_audit.md`
- `experiments/results/rating_curve_uncertainty/major_review_qc/audit/perturbation_parameter_inventory.csv`
- `experiments/results/rating_curve_uncertainty/major_review_qc/audit/model_configuration_inventory.csv`
- `experiments/results/rating_curve_uncertainty/major_review_qc/audit/quantile_crossing_input_inventory.md`
- `experiments/results/rating_curve_uncertainty/major_review_qc/audit/audit_summary.md`
