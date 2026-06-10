# High-Flow Target Sensitivity Manuscript

This folder is a standalone Overleaf package for the HESS/WRR-oriented manuscript copy. It contains LaTeX source, bibliography, selected figures, small LaTeX tables, and a zip builder.

The manuscript is organized around two experiment blocks:

- Main NeuralHydrology target-sensitivity audit using a CudaLSTM ensemble and a Quantile LSTM ensemble.
- dMG-aligned 20-epoch robustness check using dMG LSTM and dHBV ensembles.

NeuralHydrology result values come from `experiments/results/rating_curve_uncertainty/full_eval_ensemble/`. dMG-aligned values come from `experiments/results/rating_curve_uncertainty/full_eval_dmg_aligned_epoch20/` and `experiments/results/rating_curve_uncertainty/prediction_cache_dmg_aligned_epoch20/`.

Internal dMG sufficiency-check note:

- `experiments/results/rating_curve_uncertainty/full_eval_dmg_aligned_seed111_epoch20/` was a partial all-seed attempt and should not be cited.
- `experiments/results/rating_curve_uncertainty/full_eval_dmg_aligned_seed111_epoch20_seedonly/` is the valid epoch-20 seed-111 comparison directory.
- `experiments/results/rating_curve_uncertainty/full_eval_dmg_aligned_seed111_epoch50/` is the valid epoch-50 seed-111 comparison directory.

The workflow schematic is included as `figures/workflow_schematic.pdf`. No large CSVs, NPZ caches, checkpoints, or raw data are included.

To rebuild the upload archive from inside this directory:

```powershell
python build_overleaf_zip.py
```
