# Perturbation QC Report

- Epsilon verified from scenario YAML: 1e-06.
- Degenerate Q0.80/Q0.99 training-threshold pairs: 0.
- Nonfinite Q0.80/Q0.99 training-threshold pairs: 0.
- Exact-zero preservation failures across target caches: 0.
- Negative target values after clipping: 0.
- Positive original values clipped to exactly zero in cached targets: 0.
- Deterministic monotonicity violations by basin/day sort: 0.
- Stochastic monotonicity violations by basin/day sort: 611484; these are expected possible consequences of event-specific random amplitudes.
- Identical stochastic targets are shared across models through target-cache scoring: True.
