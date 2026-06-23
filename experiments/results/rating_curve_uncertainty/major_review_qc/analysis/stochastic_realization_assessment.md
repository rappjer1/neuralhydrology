# Stochastic Realization Assessment

- Each stochastic scenario has 5 stored realizations.
- Scenario-order stability, using absolute median shift and paired realization ids, is stable for all audited model-metric pairs.
- Direction stability across the five realizations is consistent for all audited scenario-model-metric groups.
- Five realizations appear adequate for qualitative direction/order statements only where both checks above are stable; interval statements should still use the basin bootstrap rather than treating realizations as independent basin samples.

## Pairwise Strong-Versus-Moderate Stability

| model | metric | strong >= moderate by absolute shift | paired realizations |
|---|---|---:|---:|
| classicallstm_ensemble | event_pinball_q095 | 5 | 5 |
| classicallstm_ensemble | mean_pinball | 5 | 5 |
| classicallstm_ensemble | peak_q50_error | 5 | 5 |
| classicallstm_ensemble | q50_mae | 5 | 5 |
| classicallstm_ensemble | q50_nse | 5 | 5 |
| standard_cudalstm_ensemble | peak_q50_error | 5 | 5 |
| standard_cudalstm_ensemble | q50_mae | 5 | 5 |
| standard_cudalstm_ensemble | q50_nse | 5 | 5 |
