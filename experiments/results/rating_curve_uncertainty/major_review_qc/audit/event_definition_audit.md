# Event Definition Audit

## Source Files And Line Evidence

- Q0.95 stochastic perturbation events are constructed in `experiments/rating_curve_uncertainty/perturbation_utils.py:113-137` by contiguous finite `q >= threshold` runs, with `min_event_gap=1` and `min_event_length=1`.
- Stochastic scenario application in `experiments/rating_curve_uncertainty/evaluate_observation_uncertainty.py:808-821` creates a NumPy `default_rng` from `_stable_seed`, then calls `apply_event_coherent_stochastic_perturbation`.
- The stochastic perturbation itself uses one basin draw and one event draw per Q0.95 event in `experiments/rating_curve_uncertainty/perturbation_utils.py:155-181`.
- Q0.99 evaluation events are built for the target cache in `experiments/rating_curve_uncertainty/evaluate_observation_uncertainty_from_cache.py:423-478`.
- The target-cache builder writes one event mask array per period/scenario/realization in `experiments/rating_curve_uncertainty/evaluate_observation_uncertainty_from_cache.py:481-534`.
- All model jobs for a given period/scenario/realization are scored from that same target cache in `experiments/rating_curve_uncertainty/evaluate_observation_uncertainty_from_cache.py:1005-1023`.
- Event metrics read cached positions and peak positions without recomputing events per model in `experiments/rating_curve_uncertainty/evaluate_observation_uncertainty_from_cache.py:591-648`.

## Behavior

- Perturbation events use Q0.95 thresholds from the training-period observed-discharge threshold table, then apply those masks to the period target being perturbed.
- Evaluation events use Q0.99 thresholds computed from the canonical run's original observations restricted to finite, scoreable samples in each basin.
- Event masks are derived from original observations, not from perturbed targets. This is explicit in `evaluate_observation_uncertainty_from_cache.py:442-447`, where `basin_reference = run.observed[...]` and `identify_high_flow_events` is called on that reference.
- Event start and end dates are the first and last cached positions in each fixed Q0.99 event (`evaluate_observation_uncertainty_from_cache.py:457-464`).
- Peak-day selection is also fixed from the original observation event: `peak_position = positions[argmax(reference_event)]` in `evaluate_observation_uncertainty_from_cache.py:452-453`.
- The event peak day cannot move across scenarios or models in the current cached workflow. The observed peak value used for scoring is read from the perturbed target at that fixed peak position.
- Basins with no finite scoreable observations or no Q0.99 event are skipped and emit no event rows. In the current test-period target cache, all 531 basins have at least one cached Q0.99 event.
- Event-to-basin aggregation for Figure 4 is not part of the full evaluator; it is a manuscript-figure QC aggregation: event rows are averaged within basin-model-realization, then stochastic realizations are collapsed to the basin-model median.

## Target-Cache Mask Consistency Check

Reference cache: `experiments/results/rating_curve_uncertainty/full_eval_ensemble/target_cache/test__original__r000.npz` has 10954 events across 531 basins.

| test target cache | events | basins | identical event ids/positions/peaks to original |
|---|---:|---:|---|
| `test__tail_amplify_20__r000` | 10954 | 531 | True |
| `test__tail_amplify_50__r000` | 10954 | 531 | True |
| `test__tail_flatten_20__r000` | 10954 | 531 | True |
| `test__tail_stochastic_moderate__r001` | 10954 | 531 | True |
| `test__tail_stochastic_moderate__r002` | 10954 | 531 | True |
| `test__tail_stochastic_moderate__r003` | 10954 | 531 | True |
| `test__tail_stochastic_moderate__r004` | 10954 | 531 | True |
| `test__tail_stochastic_moderate__r005` | 10954 | 531 | True |
| `test__tail_stochastic_strong__r001` | 10954 | 531 | True |
| `test__tail_stochastic_strong__r002` | 10954 | 531 | True |
| `test__tail_stochastic_strong__r003` | 10954 | 531 | True |
| `test__tail_stochastic_strong__r004` | 10954 | 531 | True |
| `test__tail_stochastic_strong__r005` | 10954 | 531 | True |
