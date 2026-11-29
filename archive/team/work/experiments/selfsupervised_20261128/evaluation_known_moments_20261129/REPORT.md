# Reevaluation using known hidden-target moments

All **67 feature/latent combinations** and **23 direct predictors** have been rescored. The 200- and 400-label probes retain the same five source-balanced label draws and original training targets. The strongest 400-label combination remains **all 342 features + native lexicon/rules + Barlow latent**, with CCC **0.655 ± 0.007 valence / 0.848 ± 0.015 arousal**. The existing direct v2 model reaches **0.574 / 0.743** after rescaling.

The small-label probes already had fairly good moment calibration. Their gains are modest. The direct v2 arousal output gains much more: its correlation was useful, but its previous mean/spread were a poor match to the mock labels. No representation or speech ordering was improved by this recalibration.

## Exact evaluation protocol

For every model, label budget, draw and axis independently, take the **previous model output** p on the evaluation subset, and compute:

`p_new = desired_mean + desired_sd * (p - mean(p)) / std(p, ddof=0)`

The desired values are exactly **V mean 0.485, SD 0.081; A mean 0.518, SD 0.079**. Prediction moments are estimated from the full evaluated prediction vector, without reading individual target values. All source-specific scores use this same global calibration; outputs are not independently normalized within each parliament.

The primary scores use outputs constrained to [0,1]. Every probe output remains inside [0,1] after the affine mapping. For five direct predictor variants, a few affine outputs leave that interval. In those cases, a monotone `clip(location + positive_scale * standardized_prediction, 0, 1)` mapping solves for both final mean and final SD after clipping. This avoids the loss of moment matching caused by simply clipping an affine vector. Pure affine scores and predictions are also retained as diagnostics, including their occasional invalid ranges. Maximum final mean error is **1.25e-14**, maximum final SD error **1.42e-15**.

The supplied CSV contains **3,728 IDs**. The previous study's fixed evaluation subset contains **3,611 IDs**; the other 117 were excluded because their normalized speech groups overlap the label-selection pool. This reevaluation preserves that exclusion and row order. [Excluded IDs](excluded_ids.csv) and [scored IDs, sources, groups and target values](evaluation_rows.csv) are saved. No full-3,728 score is claimed.

The target CSV is used exactly as supplied. Its moments differ slightly from the rounded requested prediction moments, and filtering to the disjoint subset changes them further:

| Population | Axis | Rows | Mean | SD (ddof=0) |
| --- | --- | --- | --- | --- |
| full_target_file | V | 3728 | 0.48470000 | 0.08110000 |
| full_target_file | A | 3728 | 0.51810000 | 0.07880000 |
| evaluated_subset | V | 3611 | 0.48201838 | 0.07953774 |
| evaluated_subset | A | 3611 | 0.51730050 | 0.07958011 |

The new labels are an affine transformation of the original labels (numerical residual below 1e-15). They provide the same per-axis Pearson ordering signal; this is a calibration experiment against proxy, not additional evidence about how proxy correlates with the hidden annotations.

Lin's CCC is `Pearson_r * C_b`, with `C_b = 2*sd_pred*sd_target / (var_pred + var_target + (mean_pred-mean_target)^2)`. Because prediction moments match your stated values and the evaluated target subset is very close, the overall final moment factors are **0.99914484 V** and **0.99993433 A**, identical across models. Thus the new overall CCC ranking is effectively the Pearson ranking. The factor would equal one if both evaluated vectors had exactly the same moments.

## Main probe comparisons

These are **research readouts fitted to proxy**, as in the original study. They are not eligible submission models under the stated restriction. Representation weights remain label-free; this run only reproduces missing 200-label readout outputs and recalibrates predictions. Five-draw SDs quantify variation in label selection, not pretraining uncertainty.

| Representation | 200 labels V | 200 labels A | 400 labels V | 400 labels A |
| --- | --- | --- | --- | --- |
| All 342 + native rules + redundancy reduction | 0.608 | 0.825 | 0.655 | 0.848 |
| Native 278 + rules + redundancy reduction | 0.600 | 0.824 | 0.644 | 0.848 |
| All 342 + redundancy reduction | 0.593 | 0.822 | 0.643 | 0.845 |
| All 342 + native lexicon and rules | 0.594 | 0.822 | 0.631 | 0.846 |
| Supplied + cached English SVD | 0.573 | 0.819 | 0.617 | 0.842 |
| Supplied + native SVD | 0.556 | 0.817 | 0.605 | 0.841 |
| Supplied 214 features | 0.528 | 0.808 | 0.579 | 0.828 |
| 32 prototype distances, native SVD | 0.605 | 0.818 | 0.630 | 0.830 |
| Redundancy reduction 32 | 0.588 | 0.775 | 0.614 | 0.794 |
| PCA 32 | 0.540 | 0.813 | 0.559 | 0.831 |
| Autoencoder 32 | 0.451 | 0.799 | 0.485 | 0.818 |
| Autoencoder 64 | 0.488 | 0.810 | 0.532 | 0.829 |
| Family-masked autoencoder 32 | 0.498 | 0.796 | 0.527 | 0.815 |
| Variational autoencoder 32 | 0.486 | 0.796 | 0.503 | 0.811 |
| Family transformer 32 | 0.490 | 0.808 | 0.508 | 0.816 |
| Native token DeepSets 32 | 0.448 | 0.703 | 0.468 | 0.716 |
| Native token CNN 32 | 0.433 | 0.730 | 0.458 | 0.744 |
| Native token transformer 32 | 0.491 | 0.720 | 0.505 | 0.736 |
| Token masking transformer 32 | 0.269 | 0.616 | 0.339 | 0.657 |

## Separate the target change from the prediction change

The middle column changes only the target CSV. The final column also rescales model predictions. The first column reproduces the earlier benchmark; all three use the same 3,611 IDs.

| Model | Original outputs / original proxy V, A | Original outputs / new proxy V, A | Rescaled outputs / new proxy V, A |
| --- | --- | --- | --- |
| All 342 + native rules + redundancy reduction | 0.653 / 0.846 | 0.507 / 0.303 | 0.655 / 0.848 |
| Supplied + cached English SVD | 0.615 / 0.840 | 0.477 / 0.301 | 0.617 / 0.842 |
| 32 prototype distances, native SVD | 0.629 / 0.828 | 0.503 / 0.293 | 0.630 / 0.830 |
| existing_v2_fixed_hedge | 0.552 / 0.479 | 0.526 / 0.569 | 0.574 / 0.743 |
| provided_nrc_raw | 0.179 / 0.082 | 0.196 / 0.189 | 0.330 / 0.268 |

![Before and after rescaling](benchmark.png)

## Direct predictors without a proxy fit

These retain their original fitted models and output definitions. No proxy label is used to fit the new output mapping; its two desired moments are supplied externally. Existing v2 remains the strongest tested direct predictor. Empirical-rank normal transforms and raw-mean transforms can differ in correlation even after identical moment matching because their relationship is nonlinear.

| Direct predictor | Original V | Original A | Rescaled V | Rescaled A |
| --- | --- | --- | --- | --- |
| existing_v2_fixed_hedge | 0.552 | 0.479 | 0.574 | 0.743 |
| semantic_to_nrc_ridge_fixed_hedge | 0.378 | 0.219 | 0.384 | 0.298 |
| glove_to_nrc_ridge_fixed_hedge | 0.364 | 0.241 | 0.373 | 0.329 |
| semantic_to_nrc_ridge_raw_mean | 0.147 | 0.070 | 0.369 | 0.318 |
| semantic_nrcV_punctuationA_fixed_hedge | 0.362 | 0.236 | 0.367 | 0.362 |
| semantic_to_nrc_mlp_fixed_hedge | 0.362 | 0.219 | 0.367 | 0.297 |
| glove_to_nrc_ridge_raw_mean | 0.123 | 0.057 | 0.366 | 0.330 |
| provided_nrc_fixed_hedge | 0.349 | 0.185 | 0.356 | 0.257 |
| glove_to_nrc_mlp_fixed_hedge | 0.343 | 0.216 | 0.348 | 0.298 |
| native_token_transformer_fixed_hedge | 0.340 | 0.224 | 0.346 | 0.303 |
| native_token_transformer_punctuationA_fixed_hedge | 0.340 | 0.293 | 0.346 | 0.422 |
| native_token_cnn_fixed_hedge | 0.336 | 0.200 | 0.343 | 0.274 |
| native_token_cnn_punctuationA_fixed_hedge | 0.336 | 0.252 | 0.343 | 0.370 |
| native_token_deepsets_fixed_hedge | 0.335 | 0.216 | 0.342 | 0.296 |
| native_token_deepsets_punctuationA_fixed_hedge | 0.335 | 0.195 | 0.342 | 0.293 |
| native_token_cnn_raw_mean | 0.125 | 0.056 | 0.335 | 0.302 |
| semantic_to_nrc_mlp_raw_mean | 0.155 | 0.076 | 0.333 | 0.302 |
| provided_nrc_raw | 0.179 | 0.082 | 0.330 | 0.268 |
| native_token_deepsets_raw_mean | 0.113 | 0.053 | 0.329 | 0.307 |
| glove_to_nrc_mlp_raw_mean | 0.142 | 0.073 | 0.314 | 0.290 |
| native_token_transformer_raw_mean | 0.136 | 0.081 | 0.304 | 0.297 |
| wordsvd_to_nrc_ridge_fixed_hedge | 0.266 | 0.190 | 0.268 | 0.258 |
| wordsvd_to_nrc_ridge_raw_mean | 0.080 | 0.059 | 0.252 | 0.304 |

The bounded correction is needed only here:

| Predictor | Axis | Affine values outside [0,1] | Final endpoints |
| --- | --- | --- | --- |
| provided_nrc_raw | V | 4 | 4 |
| provided_nrc_raw | A | 2 | 2 |
| glove_to_nrc_ridge_raw_mean | V | 3 | 3 |
| glove_to_nrc_ridge_raw_mean | A | 2 | 2 |
| glove_to_nrc_mlp_raw_mean | V | 4 | 4 |
| glove_to_nrc_mlp_raw_mean | A | 1 | 1 |
| semantic_to_nrc_ridge_raw_mean | V | 1 | 1 |
| semantic_to_nrc_mlp_raw_mean | V | 2 | 2 |

## Parliament breakdown for the strongest 400-label probe

| Parliament | Rows | V CCC | A CCC |
| --- | --- | --- | --- |
| assemblee | 926 | 0.624 | 0.847 |
| senat | 899 | 0.571 | 0.875 |
| uk_commons | 852 | 0.577 | 0.619 |
| us_congress | 934 | 0.724 | 0.883 |

These conditional scores still contain moment penalties: matching the pooled distribution does not establish the correct distribution for each parliament. The global moment information does not identify source-specific hidden target moments.

## Reproducibility and saved outputs

The original study is unchanged. Saved 400-label outputs are reused exactly, including their original clipping and float32 precision. Previously unsaved 200-label outputs are reproduced using the original RidgeCV and out-of-fold calibration code, with the same labels, seeds and feature standardization. Maximum absolute difference from the earlier mock CCC is **3.93e-09**. No normalization uses the training-domain holdout or its target moments.

- [All 67 probe combinations and all 23 direct predictors](ALL_RESULTS.md).
- [Aggregated metrics](summary.csv), [per-draw and per-parliament metrics](results.csv), and [separate V/A rankings](rankings.csv).
- [Calibration parameters and final moment checks](moment_calibration.csv), [saved-prediction validation](validation.json), [target moments](target_moments.csv), [run manifest](manifest.json), [reproduction checks](reproduction_checks.csv).
- [200-label bounded predictions](predictions_200_bounded.npz), [400-label bounded predictions](predictions_400_bounded.npz), [direct bounded predictions](predictions_direct_bounded.npz). Each array is in the row order of `evaluation_rows.csv`; probe keys are `method__draw`, with draw 0–4. Values are float64, columns V then A. Pure affine archives have the matching names ending `_affine.npz`.
- Convenient examples: [best 400-label probe, draw 0](best_probe_400_draw0.csv) and [existing v2 rescaled](existing_v2_rescaled.csv). These contain 3,611 mock-evaluation rows, not full hidden-test submissions. The draw-0 CSV is one fitted readout; the tables average five draws.
- Rerun with `/home/nucrow/W/HiParis/.venv/bin/python /home/nucrow/W/HiParis/Hickathon/work/experiments/selfsupervised_20261128/evaluation_known_moments_20261129/reevaluate.py`, then run [the report builder](make_report.py). [Evaluation source](reevaluate.py) and [execution log](reevaluate.log).

This remains an exploratory benchmark. The same mock has informed model comparisons, and matching its known moments does not establish correspondence to hidden-label rankings. For an eventual hidden-test submission, apply the chosen output mapping to that entire submission prediction vector to match its moments; the affine parameters fitted on this 3,611-row mock subset should not simply be reused.
