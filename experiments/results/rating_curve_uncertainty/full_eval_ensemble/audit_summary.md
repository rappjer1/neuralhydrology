# Rating-Curve Perturbation Sensitivity Audit

## Perturbation Effects
- test original r0: median p99 ratio=1.0000, median max ratio=1.0000, mean annual-max ratio=1.0000
- test tail_amplify_20 r0: median p99 ratio=1.2000, median max ratio=1.2000, mean annual-max ratio=1.1766
- test tail_amplify_50 r0: median p99 ratio=1.5000, median max ratio=1.5000, mean annual-max ratio=1.4402
- test tail_flatten_20 r0: median p99 ratio=0.8000, median max ratio=0.8000, mean annual-max ratio=0.8224
- test tail_stochastic_moderate r1: median p99 ratio=1.0177, median max ratio=1.0433, mean annual-max ratio=1.0284
- test tail_stochastic_moderate r2: median p99 ratio=1.0227, median max ratio=1.0235, mean annual-max ratio=1.0306
- test tail_stochastic_moderate r3: median p99 ratio=1.0083, median max ratio=1.0312, mean annual-max ratio=1.0226
- test tail_stochastic_moderate r4: median p99 ratio=1.0168, median max ratio=1.0234, mean annual-max ratio=1.0263
- test tail_stochastic_moderate r5: median p99 ratio=1.0128, median max ratio=1.0250, mean annual-max ratio=1.0310
- test tail_stochastic_strong r1: median p99 ratio=1.0648, median max ratio=1.1250, mean annual-max ratio=1.1087
- test tail_stochastic_strong r2: median p99 ratio=1.0458, median max ratio=1.1382, mean annual-max ratio=1.1054
- test tail_stochastic_strong r3: median p99 ratio=1.0424, median max ratio=1.1278, mean annual-max ratio=1.0999
- test tail_stochastic_strong r4: median p99 ratio=1.0532, median max ratio=1.1276, mean annual-max ratio=1.0990
- test tail_stochastic_strong r5: median p99 ratio=1.0518, median max ratio=1.1720, mean annual-max ratio=1.1092
- validation original r0: median p99 ratio=1.0000, median max ratio=1.0000, mean annual-max ratio=1.0000
- validation tail_amplify_20 r0: median p99 ratio=1.2000, median max ratio=1.2000, mean annual-max ratio=1.1662
- validation tail_amplify_50 r0: median p99 ratio=1.5000, median max ratio=1.5000, mean annual-max ratio=1.4137
- validation tail_flatten_20 r0: median p99 ratio=0.8000, median max ratio=0.8000, mean annual-max ratio=0.8324
- validation tail_stochastic_moderate r1: median p99 ratio=1.0093, median max ratio=1.0334, mean annual-max ratio=1.0257
- validation tail_stochastic_moderate r2: median p99 ratio=1.0131, median max ratio=1.0427, mean annual-max ratio=1.0306
- validation tail_stochastic_moderate r3: median p99 ratio=1.0016, median max ratio=1.0268, mean annual-max ratio=1.0196
- validation tail_stochastic_moderate r4: median p99 ratio=1.0140, median max ratio=1.0343, mean annual-max ratio=1.0264
- validation tail_stochastic_moderate r5: median p99 ratio=1.0066, median max ratio=1.0346, mean annual-max ratio=1.0311
- validation tail_stochastic_strong r1: median p99 ratio=1.0427, median max ratio=1.1260, mean annual-max ratio=1.1007
- validation tail_stochastic_strong r2: median p99 ratio=1.0359, median max ratio=1.1030, mean annual-max ratio=1.1004
- validation tail_stochastic_strong r3: median p99 ratio=1.0244, median max ratio=1.1181, mean annual-max ratio=1.0944
- validation tail_stochastic_strong r4: median p99 ratio=1.0158, median max ratio=1.1129, mean annual-max ratio=1.0856
- validation tail_stochastic_strong r5: median p99 ratio=1.0309, median max ratio=1.1459, mean annual-max ratio=1.0956

## Metric Shifts
- test tail_amplify_20 mean_pinball: median delta=0.029385, mean abs delta=0.029385
- test tail_amplify_20 q50_mae: median delta=0.074962, mean abs delta=0.074962
- test tail_amplify_20 q50_nse: median delta=-0.049737, mean abs delta=0.049737
- test tail_amplify_20 q95_upper_miss_rate: median delta=0.007499, mean abs delta=0.007499
- test tail_amplify_50 mean_pinball: median delta=0.084670, mean abs delta=0.084670
- test tail_amplify_50 q50_mae: median delta=0.205799, mean abs delta=0.205799
- test tail_amplify_50 q50_nse: median delta=-0.131865, mean abs delta=0.131865
- test tail_amplify_50 q95_upper_miss_rate: median delta=0.018424, mean abs delta=0.018424
- test tail_flatten_20 mean_pinball: median delta=-0.018474, mean abs delta=0.018474
- test tail_flatten_20 q50_mae: median delta=-0.048976, mean abs delta=0.048976
- test tail_flatten_20 q50_nse: median delta=0.024235, mean abs delta=0.024235
- test tail_flatten_20 q95_upper_miss_rate: median delta=-0.006192, mean abs delta=0.006192
- test tail_stochastic_moderate mean_pinball: median delta=0.005675, mean abs delta=0.005802
- test tail_stochastic_moderate q50_mae: median delta=0.014076, mean abs delta=0.013818
- test tail_stochastic_moderate q50_nse: median delta=-0.020934, mean abs delta=0.021585
- test tail_stochastic_moderate q95_upper_miss_rate: median delta=0.000713, mean abs delta=0.000822
- test tail_stochastic_strong mean_pinball: median delta=0.021937, mean abs delta=0.022707
- test tail_stochastic_strong q50_mae: median delta=0.052291, mean abs delta=0.052363
- test tail_stochastic_strong q50_nse: median delta=-0.088258, mean abs delta=0.089905
- test tail_stochastic_strong q95_upper_miss_rate: median delta=0.002525, mean abs delta=0.002656
- validation tail_amplify_20 mean_pinball: median delta=0.024856, mean abs delta=0.024856
- validation tail_amplify_20 q50_mae: median delta=0.062003, mean abs delta=0.062003
- validation tail_amplify_20 q50_nse: median delta=-0.042701, mean abs delta=0.042701
- validation tail_amplify_20 q95_upper_miss_rate: median delta=0.006527, mean abs delta=0.006527
- validation tail_amplify_50 mean_pinball: median delta=0.070377, mean abs delta=0.070377
- validation tail_amplify_50 q50_mae: median delta=0.167864, mean abs delta=0.167864
- validation tail_amplify_50 q50_nse: median delta=-0.117391, mean abs delta=0.117391
- validation tail_amplify_50 q95_upper_miss_rate: median delta=0.015668, mean abs delta=0.015668
- validation tail_flatten_20 mean_pinball: median delta=-0.016915, mean abs delta=0.016915
- validation tail_flatten_20 q50_mae: median delta=-0.044321, mean abs delta=0.044321
- validation tail_flatten_20 q50_nse: median delta=0.016895, mean abs delta=0.016895
- validation tail_flatten_20 q95_upper_miss_rate: median delta=-0.005966, mean abs delta=0.005966
- validation tail_stochastic_moderate mean_pinball: median delta=0.004400, mean abs delta=0.004430
- validation tail_stochastic_moderate q50_mae: median delta=0.009602, mean abs delta=0.010232
- validation tail_stochastic_moderate q50_nse: median delta=-0.019391, mean abs delta=0.019133
- validation tail_stochastic_moderate q95_upper_miss_rate: median delta=0.000554, mean abs delta=0.000544
- validation tail_stochastic_strong mean_pinball: median delta=0.017371, mean abs delta=0.017278
- validation tail_stochastic_strong q50_mae: median delta=0.038833, mean abs delta=0.038745
- validation tail_stochastic_strong q50_nse: median delta=-0.075954, mean abs delta=0.077604
- validation tail_stochastic_strong q95_upper_miss_rate: median delta=0.001602, mean abs delta=0.001634

## Event Shifts
- test tail_amplify_20 event_pinball_q095_mean: median delta=1.406571, mean abs delta=1.406571
- test tail_amplify_20 q50_abs_error_at_peak_mean: median delta=4.451293, mean abs delta=4.451293
- test tail_amplify_50 event_pinball_q095_mean: median delta=4.860954, mean abs delta=4.860954
- test tail_amplify_50 q50_abs_error_at_peak_mean: median delta=11.705333, mean abs delta=11.705333
- test tail_flatten_20 event_pinball_q095_mean: median delta=-0.749142, mean abs delta=0.749142
- test tail_flatten_20 q50_abs_error_at_peak_mean: median delta=-3.495698, mean abs delta=3.495698
- test tail_stochastic_moderate event_pinball_q095_mean: median delta=0.366449, mean abs delta=0.354288
- test tail_stochastic_moderate q50_abs_error_at_peak_mean: median delta=0.650786, mean abs delta=0.636468
- test tail_stochastic_strong event_pinball_q095_mean: median delta=1.525322, mean abs delta=1.534534
- test tail_stochastic_strong q50_abs_error_at_peak_mean: median delta=2.519489, mean abs delta=2.544331
- validation tail_amplify_20 event_pinball_q095_mean: median delta=1.386758, mean abs delta=1.386758
- validation tail_amplify_20 q50_abs_error_at_peak_mean: median delta=3.911250, mean abs delta=3.911250
- validation tail_amplify_50 event_pinball_q095_mean: median delta=4.581488, mean abs delta=4.581488
- validation tail_amplify_50 q50_abs_error_at_peak_mean: median delta=10.238686, mean abs delta=10.238686
- validation tail_flatten_20 event_pinball_q095_mean: median delta=-0.806309, mean abs delta=0.806309
- validation tail_flatten_20 q50_abs_error_at_peak_mean: median delta=-3.128285, mean abs delta=3.128285
- validation tail_stochastic_moderate event_pinball_q095_mean: median delta=0.294642, mean abs delta=0.305928
- validation tail_stochastic_moderate q50_abs_error_at_peak_mean: median delta=0.548728, mean abs delta=0.550378
- validation tail_stochastic_strong event_pinball_q095_mean: median delta=1.319624, mean abs delta=1.305982
- validation tail_stochastic_strong q50_abs_error_at_peak_mean: median delta=2.132237, mean abs delta=2.114289

## Ranking Robustness
- Best-model ranking changed in 6 of 390 scenario-metric checks.

