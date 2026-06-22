# Perturbation Reproducibility Audit

## Exact Numerical Parameters

- Epsilon is `1.0e-6`, from `experiments/rating_curve_uncertainty/perturbation_scenarios.yml:1` and the module default in `experiments/rating_curve_uncertainty/perturbation_utils.py:11`.
- Deterministic scenarios use log multipliers: `log(0.8) = -0.22314355131420976`, `log(1.2) = 0.1823215567939546`, and `log(1.5) = 0.4054651081081644`.
- Stochastic parameters: tail_stochastic_moderate: sigma_basin=0.1, sigma_event=0.15, base_seed=20260604, configured=20, realized_test=5; tail_stochastic_strong: sigma_basin=0.2, sigma_event=0.3, base_seed=20260605, configured=20, realized_test=5.
- The YAML declares 20 stochastic realizations, but the current full-evaluation job registry contains five test realizations for each stochastic scenario. This matches `evaluate_observation_uncertainty_from_cache.py:1039`, where the CLI default is `--stochastic-realizations 5`.

## Implementation Details

- The deterministic transform is `(original + eps) * exp(delta * tail_weight) - eps`, followed by nonnegative clipping, NaN propagation for nonfinite original values, and restoration of exact zero flows (`perturbation_utils.py:96-104`).
- The tail weight is a smoothstep function between the basin's Q0.80 and Q0.99 thresholds; values below Q0.80 receive weight 0 and values at or above Q0.99 receive weight 1 (`perturbation_utils.py:64-83`).
- If the high threshold is not greater than the low threshold, the weight degenerates to an indicator at or above the high threshold (`perturbation_utils.py:75-77`).
- Stochastic perturbations use the same Q0.80/Q0.99 tail weight, Q0.95 event masks, one basin-level normal draw, and one event-level normal draw per Q0.95 event (`perturbation_utils.py:155-181`).
- Random seeds are deterministic functions of base seed, scenario name, basin id, and realization: SHA256-derived offset modulo 2^32 in `evaluate_observation_uncertainty.py:768-770`.
- Basin effects are shared across all days in the basin for a scenario/realization; event effects are shared across all days in each Q0.95 event.
- Draws are independent conditional on the deterministic seed construction. No cross-basin or cross-event covariance is represented.
- Identical perturbed targets are shared across models. The cache workflow builds one target cache per period/scenario/realization and scores all model jobs against it (`evaluate_observation_uncertainty_from_cache.py:963-1023`).
- For a fixed stochastic draw and fixed delta, the transform is monotone in the original discharge over each continuous tail-weight interval. Because stochastic deltas can be positive or negative, the scenario can either amplify or attenuate high-flow events.

## Inventory

See `perturbation_parameter_inventory.csv` for one row per scenario.
