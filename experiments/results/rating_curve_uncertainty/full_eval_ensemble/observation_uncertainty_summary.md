# Observation Uncertainty Summary

Thresholds and tail weights use basin-specific training-period QObs(mm/d) thresholds. Raw CAMELS files and synthetic data roots were not modified.

## 1. Deterministic Metrics
- q50 NSE shifts: test tail_amplify_20: median delta -0.0497367; test tail_amplify_50: median delta -0.131865; test tail_flatten_20: median delta 0.0242347; test tail_stochastic_moderate: median delta -0.0209342; test tail_stochastic_strong: median delta -0.088258; validation tail_amplify_20: median delta -0.0427009; validation tail_amplify_50: median delta -0.117391; validation tail_flatten_20: median delta 0.0168947; validation tail_stochastic_moderate: median delta -0.0193906; validation tail_stochastic_strong: median delta -0.0759543
- q50 MAE shifts: test tail_amplify_20: median delta 0.0749619; test tail_amplify_50: median delta 0.205799; test tail_flatten_20: median delta -0.0489765; test tail_stochastic_moderate: median delta 0.0140757; test tail_stochastic_strong: median delta 0.0522905; validation tail_amplify_20: median delta 0.0620033; validation tail_amplify_50: median delta 0.167864; validation tail_flatten_20: median delta -0.044321; validation tail_stochastic_moderate: median delta 0.00960245; validation tail_stochastic_strong: median delta 0.0388331
- q50 KGE shifts: test tail_amplify_20: median delta -0.117086; test tail_amplify_50: median delta -0.2548; test tail_flatten_20: median delta 0.11825; test tail_stochastic_moderate: median delta -0.0215589; test tail_stochastic_strong: median delta -0.0842401; validation tail_amplify_20: median delta -0.108552; validation tail_amplify_50: median delta -0.241776; validation tail_flatten_20: median delta 0.0947242; validation tail_stochastic_moderate: median delta -0.0210558; validation tail_stochastic_strong: median delta -0.07945

## 2. Probabilistic Metrics
- Mean pinball shifts: test tail_amplify_20: median delta 0.0293846; test tail_amplify_50: median delta 0.0846699; test tail_flatten_20: median delta -0.0184745; test tail_stochastic_moderate: median delta 0.00567456; test tail_stochastic_strong: median delta 0.021937; validation tail_amplify_20: median delta 0.0248563; validation tail_amplify_50: median delta 0.0703768; validation tail_flatten_20: median delta -0.0169154; validation tail_stochastic_moderate: median delta 0.00440014; validation tail_stochastic_strong: median delta 0.0173708
- q05-q95 coverage shifts: test tail_amplify_20: median delta -0.00711732; test tail_amplify_50: median delta -0.0177603; test tail_flatten_20: median delta 0.00524852; test tail_stochastic_moderate: median delta -0.000852408; test tail_stochastic_strong: median delta -0.0034612; validation tail_amplify_20: median delta -0.00615639; validation tail_amplify_50: median delta -0.014967; validation tail_flatten_20: median delta 0.00518325; validation tail_stochastic_moderate: median delta -0.000685497; validation tail_stochastic_strong: median delta -0.00214303
- q95 upper-miss shifts: test tail_amplify_20: median delta 0.00749892; test tail_amplify_50: median delta 0.018424; test tail_flatten_20: median delta -0.00619221; test tail_stochastic_moderate: median delta 0.000712661; test tail_stochastic_strong: median delta 0.00252525; validation tail_amplify_20: median delta 0.00652747; validation tail_amplify_50: median delta 0.015668; validation tail_flatten_20: median delta -0.00596587; validation tail_stochastic_moderate: median delta 0.000553503; validation tail_stochastic_strong: median delta 0.00160198

## 3. Event Sensitivity
- Event q95 pinball shifts: test tail_amplify_20: median delta 1.40657; test tail_amplify_50: median delta 4.86095; test tail_flatten_20: median delta -0.749142; test tail_stochastic_moderate: median delta 0.366449; test tail_stochastic_strong: median delta 1.52532; validation tail_amplify_20: median delta 1.38676; validation tail_amplify_50: median delta 4.58149; validation tail_flatten_20: median delta -0.806309; validation tail_stochastic_moderate: median delta 0.294642; validation tail_stochastic_strong: median delta 1.31962
- Event q50 peak-error shifts: test tail_amplify_20: median delta 4.45129; test tail_amplify_50: median delta 11.7053; test tail_flatten_20: median delta -3.4957; test tail_stochastic_moderate: median delta 0.650786; test tail_stochastic_strong: median delta 2.51949; validation tail_amplify_20: median delta 3.91125; validation tail_amplify_50: median delta 10.2387; validation tail_flatten_20: median delta -3.12828; validation tail_stochastic_moderate: median delta 0.548728; validation tail_stochastic_strong: median delta 2.13224
Event metrics should be interpreted as more tail-sensitive than aggregate metrics when their shifts are larger in magnitude.

## 4. Event Tail Model Summary
- Best q95 event-pinball models by scenario: test original r0: classicallstm_ensemble_seedensemble (2.24163); test tail_amplify_20 r0: classicallstm_ensemble_seedensemble (3.6482); test tail_amplify_50 r0: classicallstm_ensemble_seedensemble (7.10259); test tail_flatten_20 r0: classicallstm_ensemble_seedensemble (1.49249); test tail_stochastic_moderate r1: classicallstm_ensemble_seedensemble (2.56469); test tail_stochastic_moderate r2: classicallstm_ensemble_seedensemble (2.60808); test tail_stochastic_moderate r3: classicallstm_ensemble_seedensemble (2.56921); test tail_stochastic_moderate r4: classicallstm_ensemble_seedensemble (2.60901); test tail_stochastic_moderate r5: classicallstm_ensemble_seedensemble (2.62861); test tail_stochastic_strong r1: classicallstm_ensemble_seedensemble (3.75856); test tail_stochastic_strong r2: classicallstm_ensemble_seedensemble (3.80139); test tail_stochastic_strong r3: classicallstm_ensemble_seedensemble (3.69079); test tail_stochastic_strong r4: classicallstm_ensemble_seedensemble (3.76695); test tail_stochastic_strong r5: classicallstm_ensemble_seedensemble (3.86313); validation original r0: classicallstm_ensemble_seedensemble (2.28996); validation tail_amplify_20 r0: classicallstm_ensemble_seedensemble (3.67672); validation tail_amplify_50 r0: classicallstm_ensemble_seedensemble (6.87145); validation tail_flatten_20 r0: classicallstm_ensemble_seedensemble (1.48365); validation tail_stochastic_moderate r1: classicallstm_ensemble_seedensemble (2.57871); validation tail_stochastic_moderate r2: classicallstm_ensemble_seedensemble (2.56553)
If event-level metric magnitudes change under perturbed targets, the original event conclusion is observation-uncertainty sensitive even when the same clean-paper model remains best.

## 5. Best-Model Identity Audit
- Best-model identity changed in 6 of 390 period/scenario/realization/metric checks.
These identity checks are retained as an audit; the clean-paper interpretation emphasizes metric magnitudes and event-level sensitivity.

## 6. Stochastic Perturbations
- Stochastic realization summary: 260 scenario/realization/metric summaries; median mean shift -9.37032e-05

## 7. Sensitivity Motivation
Evaluation-only sensitivity is sufficient to motivate follow-up uncertainty-aware experiments when metric magnitudes or event conclusions change under plausible rating-curve perturbations.

## Perturbation Audit
- test original r0: median p99 ratio 1.0000, median max ratio 1.0000, median changed fraction 0.0000
- test tail_amplify_20 r0: median p99 ratio 1.2000, median max ratio 1.2000, median changed fraction 0.2371
- test tail_amplify_50 r0: median p99 ratio 1.5000, median max ratio 1.5000, median changed fraction 0.2371
- test tail_flatten_20 r0: median p99 ratio 0.8000, median max ratio 0.8000, median changed fraction 0.2371
- test tail_stochastic_moderate r1: median p99 ratio 1.0177, median max ratio 1.0433, median changed fraction 0.2371
- test tail_stochastic_moderate r2: median p99 ratio 1.0227, median max ratio 1.0235, median changed fraction 0.2371
- test tail_stochastic_moderate r3: median p99 ratio 1.0083, median max ratio 1.0312, median changed fraction 0.2371
- test tail_stochastic_moderate r4: median p99 ratio 1.0168, median max ratio 1.0234, median changed fraction 0.2371
- test tail_stochastic_moderate r5: median p99 ratio 1.0128, median max ratio 1.0250, median changed fraction 0.2371
- test tail_stochastic_strong r1: median p99 ratio 1.0648, median max ratio 1.1250, median changed fraction 0.2371
- test tail_stochastic_strong r2: median p99 ratio 1.0458, median max ratio 1.1382, median changed fraction 0.2371
- test tail_stochastic_strong r3: median p99 ratio 1.0424, median max ratio 1.1278, median changed fraction 0.2371
- test tail_stochastic_strong r4: median p99 ratio 1.0532, median max ratio 1.1276, median changed fraction 0.2371
- test tail_stochastic_strong r5: median p99 ratio 1.0518, median max ratio 1.1720, median changed fraction 0.2371
- validation original r0: median p99 ratio 1.0000, median max ratio 1.0000, median changed fraction 0.0000
- validation tail_amplify_20 r0: median p99 ratio 1.2000, median max ratio 1.2000, median changed fraction 0.2081
- validation tail_amplify_50 r0: median p99 ratio 1.5000, median max ratio 1.5000, median changed fraction 0.2081
- validation tail_flatten_20 r0: median p99 ratio 0.8000, median max ratio 0.8000, median changed fraction 0.2081
- validation tail_stochastic_moderate r1: median p99 ratio 1.0093, median max ratio 1.0334, median changed fraction 0.2081
- validation tail_stochastic_moderate r2: median p99 ratio 1.0131, median max ratio 1.0427, median changed fraction 0.2081
- validation tail_stochastic_moderate r3: median p99 ratio 1.0016, median max ratio 1.0268, median changed fraction 0.2081
- validation tail_stochastic_moderate r4: median p99 ratio 1.0140, median max ratio 1.0343, median changed fraction 0.2081
- validation tail_stochastic_moderate r5: median p99 ratio 1.0066, median max ratio 1.0346, median changed fraction 0.2081
- validation tail_stochastic_strong r1: median p99 ratio 1.0427, median max ratio 1.1260, median changed fraction 0.2081
- validation tail_stochastic_strong r2: median p99 ratio 1.0359, median max ratio 1.1030, median changed fraction 0.2081
- validation tail_stochastic_strong r3: median p99 ratio 1.0244, median max ratio 1.1181, median changed fraction 0.2081
- validation tail_stochastic_strong r4: median p99 ratio 1.0158, median max ratio 1.1129, median changed fraction 0.2081
- validation tail_stochastic_strong r5: median p99 ratio 1.0309, median max ratio 1.1459, median changed fraction 0.2081
