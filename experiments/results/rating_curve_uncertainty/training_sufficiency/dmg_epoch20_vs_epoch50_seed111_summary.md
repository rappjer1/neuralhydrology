# dMG Epoch20 vs Epoch50 Seed111 Comparison

This report compares the dMG-aligned 50-epoch seed111 rerun against the 20-epoch seed111 runs and the 20-epoch seed ensemble. It does not modify the existing epoch20 benchmark.

## Baseline Skill

- dmg_lstm epoch50_seed111 vs epoch20_seed111: delta NSE=0.0121, delta MAE=-0.0066 mm/day, delta median basin NSE=0.0298; material=False
- dmg_lstm epoch50_seed111 vs epoch20_ensemble: delta NSE=0.0070, delta MAE=-0.0063 mm/day, delta median basin NSE=0.0221; material=False
- dhbv epoch50_seed111 vs epoch20_seed111: delta NSE=0.0041, delta MAE=-0.0099 mm/day, delta median basin NSE=0.0176; material=False
- dhbv epoch50_seed111 vs epoch20_ensemble: delta NSE=0.0029, delta MAE=-0.0054 mm/day, delta median basin NSE=0.0103; material=False

Thresholds: |delta NSE| > 0.03, |delta MAE| > 0.05 mm/day, or |delta median basin NSE| > 0.03.

## Perturbation Sensitivity

### Epoch50 vs epoch20_seed111

- dmg_lstm: event peak-error pattern correlation=0.9925, scenario ordering unchanged=True
- dhbv: event peak-error pattern correlation=0.9989, scenario ordering unchanged=True

### Epoch50 vs epoch20_ensemble

- dmg_lstm: event peak-error pattern correlation=0.9953, scenario ordering unchanged=True
- dhbv: event peak-error pattern correlation=0.9997, scenario ordering unchanged=True

## Recommendation Answers

1. Did epoch50 materially improve baseline skill relative to epoch20? No using the predefined thresholds against epoch20 seed111.
2. Did epoch50 materially change perturbation sensitivity? No for the seed111 event peak-error pattern.
3. Is the 20-epoch dMG block defensible as a robustness check? Yes; it still should not be described as a full default dMG benchmark.
4. Should we run seeds 222 and 333 to epoch50? Not required for a robustness-check claim; optional for stronger claims.
5. Should the manuscript remain at 20-epoch dMG with a sufficiency note? Keep epoch20 dMG as a robustness check with a sufficiency note.
6. Caveats that remain after epoch50: LSTM is not at default 300 epochs, perturbations are stylized, rating curves are not directly estimated, dMG thresholds use cached simulation-period observations, and the design perturbs evaluation targets only.

## Output Files

- Metrics CSV: `experiments/results/rating_curve_uncertainty/training_sufficiency/dmg_epoch20_vs_epoch50_seed111_metrics.csv`
- Sensitivity CSV: `experiments/results/rating_curve_uncertainty/training_sufficiency/dmg_epoch20_vs_epoch50_seed111_sensitivity.csv`
- Recommendation JSON: `experiments/results/rating_curve_uncertainty/training_sufficiency/dmg_epoch20_vs_epoch50_seed111_recommendation.json`
- Figures:
  - `experiments/figures/rating_curve_uncertainty/training_sufficiency/dmg_epoch20_vs_epoch50_baseline.pdf`
  - `experiments/figures/rating_curve_uncertainty/training_sufficiency/dmg_epoch20_vs_epoch50_baseline.png`
  - `experiments/figures/rating_curve_uncertainty/training_sufficiency/dmg_epoch20_vs_epoch50_sensitivity.pdf`
  - `experiments/figures/rating_curve_uncertainty/training_sufficiency/dmg_epoch20_vs_epoch50_sensitivity.png`
