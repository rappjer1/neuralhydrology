# HESS/WRR revision notes

This folder is a manuscript copy created from `overleaf_rating_curve_uncertainty_multimodel_clean/` for a hydrology-journal framing. The source manuscript folder was not overwritten.

## Framing

The manuscript is framed as a high-flow observed-target sensitivity audit, not calibrated rating-curve uncertainty quantification. Model predictions are held fixed and observed discharge targets are perturbed only for evaluation. The main experiment block is the NeuralHydrology deterministic and quantile LSTM ensemble analysis. The dMG-aligned LSTM/dHBV block is a secondary 20-epoch same-target robustness check.

## Main caveats

- Perturbations are stylized sensitivity scenarios and do not replace station-specific rating-curve uncertainty estimates.
- NeuralHydrology thresholds use training-period observations from model configuration files.
- dMG thresholds use cached dMG simulation-period observations because those caches do not include NeuralHydrology configuration paths.
- The dMG block remains a 20-epoch robustness check, not a default-schedule dMG model study.
- The seed-111 dMG continuation from 20 to 50 epochs did not materially change baseline skill or event-sensitivity patterns, so seeds 222 and 333 were not continued to 50 epochs for the manuscript claim.

## Internal provenance notes

- `full_eval_dmg_aligned_seed111_epoch20/` was a partial all-seed attempt and should not be cited.
- `full_eval_dmg_aligned_seed111_epoch20_seedonly/` is the valid seed-111 epoch20 versus epoch50 comparison directory.
- Large CSVs, prediction caches, and training outputs are intentionally not included in the Overleaf folder.
