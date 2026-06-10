# Training Sufficiency Plan

Generated: 2026-06-09T17:05:46

This report inspects existing artifacts only. It does not launch training, rerun perturbation evaluation, or modify raw data.

## Current State

### dMG-aligned benchmark

- Runs inventoried: 6
- Models: dhbv, dmg_lstm
- Seeds: 111, 222, 333
- Completed epoch range: 20 to 20
- Prediction files present: 6/6
- Baseline metric rows present: 6/6
- Perturbation evaluation status: completed=28
- Default config epochs: dMG LSTM 300; dHBV 100. The current comparison uses a 20-epoch override.

### Leave-one-region-out NeuralHydrology benchmark

- Runs inventoried: 42
- Models: classicallstm, standard_cudalstm
- Seeds: 111, 222, 333
- Regions: 1, 2, 3, 4, 5, 6, 7
- Completed epoch range: 3 to 3
- Prediction files present: 42/42
- Baseline metric rows present: 42/42
- Perturbation evaluation status: completed=196
- Current configs target 3 epochs. This is diagnostic, not a fully trained regional benchmark.

### Main NeuralHydrology cached ensemble experiment

- Classification: no retraining needed for the current target-uncertainty thesis, assuming the existing ensemble runs remain the main analysis.
- Reason: the main experiment is based on already established cached NeuralHydrology ensemble predictions. The current reviewer risk is concentrated in supporting dMG and leave-one-region-out blocks.

## Undertraining Risks

- dMG-aligned epoch20 block: optional robustness improvement if it remains a same-target diagnostic; recommended if kept in the main text as model-family robustness evidence; required only for strong dMG benchmark claims.
- Leave-one-region-out epoch3 block: optional if supplemental; recommended if kept in main text as spatial-generalization evidence; required only for strong regional benchmark/generalization claims.
- Main NeuralHydrology cached ensemble: no retraining needed unless the manuscript makes new claims beyond evaluation-time target perturbation sensitivity.

## Runtime Estimates

- dMG LSTM seconds/epoch: 7.5
- dHBV seconds/epoch: 317.6
- standard CudaLSTM region-holdout seconds/epoch: 156.9
- classical quantile LSTM region-holdout seconds/epoch: 87.2
- Option 1A dMG to 100 epochs, new-output-dir estimate: 27.1 GPU hours
- Option 1B dMG defaults, new-output-dir estimate: 28.3 GPU hours
- Option 2A region-holdout to 20 epochs, new-output-dir estimate: 28.5 GPU hours
- Option 2B region-holdout to 50 epochs, new-output-dir estimate: 71.2 GPU hours
- Existing dMG epoch20 output size: 0.37 GB
- Existing region-holdout epoch3 run size: 2.56 GB

These estimates assume new output directories to preserve existing epoch-20 and epoch-3 outputs. They are approximate because data loading, validation, and checkpoint writes vary by run.

## Training Options

### Option 0: No new training

- Training jobs: 0
- Existing completed jobs: all current result jobs retained
- New jobs required: 0
- Approximate GPU hours: 0.0
- Expected reduction in reviewer concern: low to moderate; depends on moving/softening supporting blocks
- Risks: Reviewer may still object if dMG or region-holdout remains central.
- Figure/table impact: Move dMG and leave-one-region-out to supplement or keep as explicitly diagnostic.

### Option 1A: Strengthen dMG only to 100 epochs for both families

- Training jobs: 6
- Existing completed jobs: 6
- New jobs required: 6
- Approximate GPU hours: 27.1
- Expected reduction in reviewer concern: moderate to high for dMG robustness claims
- Risks: dMG LSTM documented default is 300 epochs, so 100 is stronger but still not default for LSTM.
- Figure/table impact: Rebuild dMG ensemble caches, rerun dMG perturbation evaluation, update dMG table/figures.

### Option 1B: Strengthen dMG to documented defaults: LSTM 300 / dHBV 100

- Training jobs: 6
- Existing completed jobs: 6
- New jobs required: 6
- Approximate GPU hours: 28.3
- Expected reduction in reviewer concern: high for dMG benchmark objections
- Risks: Highest dMG runtime; may expose threshold-basis caveat as the next reviewer concern.
- Figure/table impact: Could remove 20-epoch caveat for dMG; still must mention dMG threshold basis.

### Option 2A: Strengthen leave-one-region-out to 20 epochs

- Training jobs: 42
- Existing completed jobs: 42
- New jobs required: 42
- Approximate GPU hours: 28.5
- Expected reduction in reviewer concern: moderate for spatial-generalization diagnostic
- Risks: Resume support and runtime need a pilot; classic quantile validation curves are limited.
- Figure/table impact: Rebuild held-out caches and region-holdout perturbation figures/tables.

### Option 2B: Strengthen leave-one-region-out to 50 epochs

- Training jobs: 42
- Existing completed jobs: 42
- New jobs required: 42
- Approximate GPU hours: 71.2
- Expected reduction in reviewer concern: high if region-holdout remains in main text
- Risks: Large runtime; may be disproportionate because region-holdout is supporting material.
- Figure/table impact: Could keep leave-one-region-out in main text with fewer undertraining caveats.

### Option 3: Full robustness upgrade

- Training jobs: 48
- Existing completed jobs: 48
- New jobs required: 48
- Approximate GPU hours: 55.6
- Expected reduction in reviewer concern: highest
- Risks: Highest runtime and manuscript churn; still leaves stylized perturbation caveats.
- Figure/table impact: Regenerate dMG and region-holdout caches, evaluations, figures, and text.

## Learning Curve and Convergence Diagnostics

- wrote dMG training loss curves: `experiments/figures/rating_curve_uncertainty/training_sufficiency/dmg_learning_curves.pdf`, `experiments/figures/rating_curve_uncertainty/training_sufficiency/dmg_learning_curves.png`
- wrote region-holdout learning curves: `experiments/figures/rating_curve_uncertainty/training_sufficiency/region_holdout_learning_curves.pdf`, `experiments/figures/rating_curve_uncertainty/training_sufficiency/region_holdout_learning_curves.png`
- wrote runtime estimate figure: `experiments/figures/rating_curve_uncertainty/training_sufficiency/training_runtime_estimates.pdf`, `experiments/figures/rating_curve_uncertainty/training_sufficiency/training_runtime_estimates.png`
- dMG per-batch losses were summarized by epoch where large logs were available.
- Region-holdout standard CudaLSTM validation NSE is available for existing epoch-3 runs.
- Region-holdout classical quantile LSTM validation curves are limited because validation is disabled in those configs.
- Convergence cannot be fully assessed from epoch-3 or epoch-20 endpoints alone; continuation pilots are the lower-risk next step.

## Proposed Continuation Pilots

### Pilot 1: dMG rerun pilot

Run seed111 for both dMG LSTM and dHBV to 50 epochs in a new output directory, then compare baseline metrics and perturbation sensitivity against epoch20.

```powershell
R:\Code\Envs\dhbv_generic\python.exe experiments\dhbv\run_dmg_aligned_full_seed.py --model both --seed 111 --device cuda:0 --max-epochs 50 --skip-existing --output-dir experiments\results\dmg_aligned_benchmark\full_seed111_epoch50
```

### Pilot 2: region-holdout continuation pilot

Run regions 3 and 7 for both model families, seed111, to 20 epochs. Region 3 is a lower-skill diagnostic region and Region 7 had high event sensitivity.

```powershell
R:\Code\Envs\nh_quantum\python.exe experiments\rating_curve_uncertainty\run_region_holdout_full.py --execute --models standard_cudalstm classicallstm --regions 3 7 --seeds 111 --epochs 20 --device cuda:0 --skip-existing --max-runs 4
```

## Decision Criteria

### dMG

- If epoch100/default median NSE changes by less than 0.03 from epoch20 and event peak-error scenario ordering is unchanged, keep the current dMG result and report epoch20 as sufficient for robustness.
- If baseline metrics improve substantially but perturbation-sensitivity patterns remain similar, update the manuscript with longer-run results.
- If model rankings or sensitivity conclusions change, replace the dMG section.

### Leave-one-region-out

- If epoch20/50 retains the same qualitative event-sensitivity pattern, keep it in the main text or supplement depending on manuscript length.
- If epoch3 is unstable, replace it with the longer run or move epoch3 to supplement.
- If cost is high and results are not central, move leave-one-region-out to supplement.

Quantitative gates: median NSE change < 0.03 is small; event peak-error shift pattern correlation > 0.9 is stable; unchanged scenario ordering is stable; ranking-change heatmaps remain secondary if metric-shift heatmaps are stable.

## How Longer Training Would Affect Manuscript Claims

- dMG: default-length training would allow removing the phrase '20-epoch' from the dMG benchmark. A 100-epoch same-count schedule would reduce but not eliminate that caveat for the LSTM default.
- Model-family robustness: longer dMG training would support stronger dMG LSTM versus dHBV robustness language, especially if sensitivity patterns remain stable.
- Leave-one-region-out: epoch20/50 would make it more defensible to keep the region-holdout block in the main text as spatial-generalization evidence.
- Figures/tables to regenerate: dMG prediction caches, dMG ensemble cache, dMG perturbation evaluation, dMG baseline and sensitivity figures/tables; region-holdout prediction caches, held-out ensemble caches, perturbation evaluation, baseline and event-sensitivity figures/tables.
- Caveats that remain even after longer training: perturbations are stylized target-sensitivity scenarios; rating curves are not directly estimated; dMG threshold basis differs unless reworked; evaluation-only design does not test training with perturbed labels.

## Recommendation

Do not launch full longer training yet. Run Pilot 1 first if the dMG block remains in the main text. Run Pilot 2 only if leave-one-region-out remains in the main text rather than supplement. If speed matters, Option 0 is scientifically acceptable if the manuscript softens the supporting blocks and keeps the main thesis on the established NeuralHydrology ensemble.

Next exact command:

```powershell
R:\Code\Envs\dhbv_generic\python.exe experiments\dhbv\run_dmg_aligned_full_seed.py --model both --seed 111 --device cuda:0 --max-epochs 50 --skip-existing --output-dir experiments\results\dmg_aligned_benchmark\full_seed111_epoch50
```

## Output Files

- Inventory CSV: `experiments/results/rating_curve_uncertainty/training_sufficiency/training_sufficiency_inventory.csv`
- Recommendation JSON: `experiments/results/rating_curve_uncertainty/training_sufficiency/training_sufficiency_recommendation.json`
- Proposed commands: `experiments/results/rating_curve_uncertainty/training_sufficiency/proposed_training_commands.ps1`
- Figures: `experiments/figures/rating_curve_uncertainty/training_sufficiency`
