# Parliamentary affect experiments

The strongest validation proxy result in this run is `ensemble_manual_oof_simplex`: **0.701 / 0.830 (mean 0.766)**. Its 95% cluster-bootstrap interval for the mean CCC is **[0.746, 0.784]**. The direct Extra Trees control scores **0.685 / 0.820 (mean 0.752)**. Compact representations help some restricted baselines, but the complete supplied feature set remains a strong foundation.

This run evaluated **78 model configurations and 175 additional label-budget fits**. All final supervised fits use genuine manual annotations. **No proxy target values were used to train representations, regression heads, select ridge penalties, or fit ensemble weights.** The only external pretrained model added in this run is GloVe 6B 50d. Neural encoders were initialized from scratch.

## Main results

Every number below is Lin's CCC against the 3,728 rows in `y_test_1pct_mock_rescaled.csv`, after matching the predictions to V mean 0.485 and population SD 0.081, and A mean 0.518 and population SD 0.079. The displayed mean is the arithmetic mean of the two CCCs for comparison; the organizers' aggregation rule is unknown.

| Configuration | Valence CCC | Arousal CCC | Mean CCC |
| --- | --- | --- | --- |
| ensemble_manual_oof_simplex | 0.701 | 0.830 | 0.766 |
| ensemble_direct_trees | 0.700 | 0.830 | 0.765 |
| direct_extra_trees | 0.685 | 0.820 | 0.752 |
| direct_lightgbm | 0.665 | 0.822 | 0.744 |
| direct_all | 0.644 | 0.805 | 0.724 |
| augment_all_ssl_semantics_to_nrc_context | 0.650 | 0.813 | 0.732 |
| rbf_dae32 | 0.644 | 0.811 | 0.727 |
| ssl_semantics_to_all_derived_predicted_features | 0.641 | 0.772 | 0.707 |
| ssl_semantics_to_all_derived | 0.602 | 0.738 | 0.670 |
| direct_glove_word | 0.521 | 0.715 | 0.618 |
| pca_all_64 | 0.599 | 0.789 | 0.694 |
| scarf32 | 0.614 | 0.759 | 0.686 |
| dae64 | 0.581 | 0.796 | 0.688 |
| dae32 | 0.547 | 0.775 | 0.661 |
| token_nrc32 | 0.519 | 0.672 | 0.596 |
| token_dae32 | 0.394 | 0.677 | 0.536 |
| zero_shot_nrc_mean | 0.373 | 0.255 | 0.314 |

![Comparison of representative methods](</home/nucrow/W/HiParis/Hickathon Work Codex/experiments/democracy_ssl_20261129/comparison.png>)

The best observed model improves on all-feature ridge by 0.041 mean CCC. A paired bootstrap over normalized-text groups gives an interval of [0.033, 0.049] for that difference. This interval concerns agreement with the validation proxy. Trying many configurations on the same proxy set also makes the maximum observed score an optimistic estimate of future performance.

## What the experiments suggest

1. **Keep a direct-feature supervised control.** With only 622 labels, Extra Trees and shallow LightGBM outperform the standalone bottlenecks tested here. A small supervised head can already use the dictionary statistics, discourse features, punctuation, and TF-IDF directions effectively.
2. **Use self supervision as an auxiliary representation.** Adding a learned NRC/context representation to all supplied features gives 0.650 / 0.813 (mean 0.732), versus 0.644 / 0.805 (mean 0.724) for the ridge control. Compare this improvement with the stronger tree controls before choosing a submission.
3. **Predicting lexical sentiment is not sufficient for excerpt sentiment.** The GloVe-to-NRC MLP reconstructs NRC means well, yet its standalone head scores 0.455 / 0.636 (mean 0.546). The observed NRC means without manual fitting score 0.373 / 0.255 (mean 0.314). Token intensity, speech acts, negation, and transcript style require additional information or human anchoring.
4. **Punctuation pretexts need a language check.** Exclamation marks occur in 24.6% of Assemblée excerpts and 25.3% of Sénat excerpts, versus 0.35% of Commons excerpts and 0.17% of Congress excerpts. The all-source punctuation/style latent scores 0.473 / 0.712 (mean 0.592); the French-only variant scores 0.434 / 0.711 (mean 0.572). These targets capture transcription practice as well as affect.
5. **A stronger reconstruction objective does not guarantee a better downstream representation.** PCA, denoising, family masking, a variational bottleneck, and contrastive learning retain different information. Their downstream scores, rather than reconstruction losses, should guide further work.

The strongest standalone feature-prediction variant uses the 164 decoded multitask outputs: 0.641 / 0.772 (mean 0.707), compared with 0.521 / 0.715 (mean 0.618) for ridge on its exact raw inputs. The 64-dimensional bottleneck itself gives 0.602 / 0.738 (mean 0.670). The pretrained decoder therefore supplies a useful nonlinear feature expansion for the final linear head in this experiment.

The compact DAE32 latent scores 0.547 / 0.775 (mean 0.661) with a linear readout but 0.644 / 0.811 (mean 0.727) with an RBF readout. Some useful information is therefore present in the small latent without being linearly accessible. A weak linear-probe score alone does not establish that the encoder discarded the relevant signal.

## Data and separation of labels

Both supplied feature CSVs are used as an unlabeled corpus: **869,896 train rows plus 372,812 test rows**, totaling **1,242,708**. The 214 supplied numeric features are joined by ID to 64 word-SVD and 64 character-SVD coordinates. IDs, dates, text, and source identifiers are excluded from predictive inputs, apart from the explicit source-only control.

The remote raw-feature and text caches were checked against the supplied CSVs with complete numeric fingerprints at float32 precision and complete text/metadata fingerprints. Both SVD Parquet files and the French translation Parquet also matched their supplied copies by SHA-256. `source_manifest.json`, `remote_manifest.json`, and `token_provenance.json` record provenance. Original files were left intact.

Both `sample_x_test.csv` and `sample_x_test_with_proxy.csv` actually contain 10,000 IDs from the main training partition. Their filenames do not identify the 3,728-row validation feature set. Every primary evaluation here instead joins the rescaled mock target IDs directly to `x_test_final.csv`. The proxy columns in the sample file were not used.

The 622 manual annotation rows contain **580 distinct normalized texts**. Five-fold stratified group cross-validation keeps identical normalized texts together and balances source where possible. It selects regularization separately for V and A. The manual labels remain on their original scale: V mean approximately 0.463 and SD 0.162; A mean approximately 0.332 and SD 0.205. For a ridge model with an intercept, positive affine rescaling of the targets would yield the same final moment-matched predictions.

The proxy set has **3446 distinct normalized texts**. There are **no shared IDs and no identical normalized texts** between the manual and proxy sets. The strict no-overlap evaluation therefore retains all 3,728 rows. Unlabeled proxy-row features can participate in representation training, as authorized; their proxy scores do not.

The source counts in the manual set are 165 Commons, 157 Sénat, 155 Assemblée, and 145 Congress. The corresponding proxy counts are 853, 951, 990, and 934.

Ridge penalties normally range over 1, 10, 100, and 1,000, chosen by pooled manual out-of-fold correlation separately for V and A. A wider all-feature check extends to 100,000 and retains 1,000 for both targets. Frozen representations are standardized across the unlabeled corpus and clipped to ±10 before probing. Extra Trees uses 400 trees, minimum leaf size 5, maximum feature fraction 0.8, and seed 2026. LightGBM uses 250 trees, maximum depth 3, seven leaves, minimum child size 25, learning rate 0.035, and L2 penalty 10. Tree controls consume raw numeric features.

## Feature prediction methods

The semantic inputs are GloVe means alone, or GloVe means plus word TF-IDF/SVD. Character TF-IDF and all explicit punctuation, length, NRC, and context features are excluded from the punctuation pretext's inputs. The input word features treat punctuation as separators; masking an exclamation mark with a space therefore exposes no explicit exclamation coordinate to the learner.

For French rows, these semantic inputs use the existing translations. Translation word choices can retain indirect punctuation cues; the experiment masks feature access and does not regenerate translations after corrupting the original text.

The tested objectives are:

- Linear ridge from GloVe, and from GloVe plus word SVD, to the complete 32-dimensional NRC family. The predicted NRC vector becomes a compact representation, and its V/A means also form annotation-free controls.
- A 50 → 256 → 16 → 256 → 32 MLP predicting NRC statistics from GloVe means.
- A 114 → 256 → 32 encoder predicting the 60 NRC and context features, using feature corruption during training.
- A 16-dimensional encoder predicting 12 punctuation/style targets: exclamation and question presence, English-view negation, thanks, positive/negative framing, confrontation, cooperation, intensification, hedging, certainty, and uppercase fraction. This is tested on all sources and on French sources only.
- A 64-dimensional multitask encoder predicting all 164 non-GloVe, non-SVD features from GloVe and word SVD. The latent and decoded outputs are evaluated separately.
- Regularized CCA between the 178 semantic dimensions and the 60 NRC/context dimensions, followed by a linear probe on the semantic-side 32-dimensional projection.

The MLPs use standardized, clipped feature targets and mean squared error. They train for at most ten epochs, with 20,000 unlabeled rows reserved for checkpoint selection and early stopping. NRC and other derived features are pseudo-targets, never human sentiment labels. The rows in this unlabeled diagnostic split are not grouped by text, so its reconstruction statistics can benefit from repeated phrases; the downstream proxy evaluation remains separate from manual supervision.

Selected unlabeled holdout reconstruction diagnostics:

| Pretext model | Feature predicted | Holdout R² |
| --- | --- | --- |
| ssl_semantics_to_punctuation_style | exclamation_present | 0.550 |
| ssl_semantics_to_punctuation_style | question_present | 0.513 |
| ssl_fr_semantics_to_punctuation_style | exclamation_present | 0.546 |
| ssl_fr_semantics_to_punctuation_style | question_present | 0.587 |
| ssl_glove_to_nrc | nrc_V_mean | 0.769 |
| ssl_glove_to_nrc | nrc_A_mean | 0.760 |
| ssl_semantics_to_nrc_context | nrc_V_mean | 0.723 |
| ssl_semantics_to_nrc_context | nrc_A_mean | 0.717 |
| ssl_semantics_to_all_derived | nrc_V_mean | 0.699 |
| ssl_semantics_to_all_derived | nrc_A_mean | 0.690 |
| ssl_semantics_to_all_derived | exclamation_present | 0.537 |
| ssl_semantics_to_all_derived | question_present | 0.485 |

These R² values assess the feature-reconstruction task, not the final V/A task.

## Unsupervised latent methods

All full-feature encoders use 342 standardized numeric inputs clipped to ±8. The decoder loss gives each official feature family equal total weight so the two 64-dimensional SVD families do not dominate solely through their size.

- **PCA:** 16, 32, and 64 coordinates, for the complete feature space and the semantic-only view. The randomized decomposition is fitted to a reproducible 250,000-row corpus sample.
- **Autoencoder:** a 256-unit hidden layer, bottleneck 32 or 64, then a 256-unit decoder.
- **Denoising autoencoder:** bottlenecks 16, 32, and 64; 30% feature masking plus Gaussian noise with SD 0.05.
- **Family masking:** mask an entire randomly selected family for each row, plus 10% independent feature masking; reconstruct the complete feature vector through a 32-dimensional bottleneck.
- **Variational autoencoder:** a 32-dimensional Gaussian latent with KL weight 0.01 and corrupted inputs. The posterior mean is the downstream representation.
- **SCARF-style contrastive model:** 40% of input coordinates are replaced from other rows; symmetric contrastive cross-entropy uses temperature 0.2 and batches of 1,024. A 32-dimensional encoder is frozen after five epochs. This is an adaptation inspired by SCARF, rather than a claim to reproduce its complete published protocol.
- **Cluster distances:** distances to 32 MiniBatchKMeans centers fitted in the 178-dimensional semantic view.
- **Nonlinear probes:** RBF kernel ridge on frozen DAE32 and PCA32 latents, with kernel width and penalty selected only through manual group cross-validation.

AdamW uses learning rate 0.001 and weight decay 0.0001. Tabular neural models use seed 2026. The limited label-budget repeats below change the labeled subset, not neural initialization; they do not establish seed stability of representation training.

## Token representations

The token models use frozen **GloVe 6B 50d**, not a larger pretrained text encoder. The English text view uses original English excerpts and the supplied translated French map. Unicode-letter tokenization, lowercasing, and omission of out-of-vocabulary words match the GloVe procedure. At most 64 known tokens are kept, sampled evenly across long excerpts.

The direct controls pool each token coordinate with mean alone, or with mean, SD, minimum, and maximum, giving 50 and 200 dimensions. The learned DeepSets-style encoder maps each token 50 → 64 → 32, concatenates mean and maximum pooling, and maps 64 → 64 → 32 to the excerpt latent. It receives 25% token dropout during training. One decoder reconstructs the 100-dimensional GloVe mean/SD vector; another predicts the 60 NRC/context statistics. Both train for at most seven epochs and then freeze before ridge fitting.

Token denoising gives 0.394 / 0.677 (mean 0.536); token NRC prediction gives 0.519 / 0.672 (mean 0.596). These models retain distributional information absent from a simple mean, but their pooling is permutation invariant. They cannot directly represent the order of negation or local syntax. The 64-token sampling can also omit emotionally important words in long excerpts.

## Label budget results

The following fits all use **ridge alpha 100**, including the 622-label comparison. At 200 and 400 labels, three subsets use seeds 2026, 2027, and 2028. The 622-label fit is a single fit to every manual row. The annotations outside a subset do not fit that subset's head or select its penalty. Feature preprocessing and the frozen representation remain label-free and use the whole corpus.

These fixed-penalty results are distinct from the main table, whose full-label ridge penalties are cross-validated. Error bars measure variation across three random subsets, not a confidence interval. Counts refer to annotation rows, including repeated texts.

| Representation | Manual labels | Fits | Mean V CCC | Mean A CCC | Mean CCC | Subset SD |
| --- | --- | --- | --- | --- | --- | --- |
| dae32 | 200 | 3 | 0.510 | 0.767 | 0.638 | 0.019 |
| dae32 | 400 | 3 | 0.532 | 0.771 | 0.651 | 0.008 |
| dae32 | 622 | 1 | 0.547 | 0.775 | 0.661 | — |
| direct_all | 200 | 3 | 0.556 | 0.734 | 0.645 | 0.013 |
| direct_all | 400 | 3 | 0.588 | 0.768 | 0.678 | 0.010 |
| direct_all | 622 | 1 | 0.606 | 0.790 | 0.698 | — |
| pca_all_32 | 200 | 3 | 0.523 | 0.739 | 0.631 | 0.025 |
| pca_all_32 | 400 | 3 | 0.564 | 0.774 | 0.669 | 0.010 |
| pca_all_32 | 622 | 1 | 0.564 | 0.782 | 0.673 | — |
| scarf32 | 200 | 3 | 0.566 | 0.743 | 0.654 | 0.012 |
| scarf32 | 400 | 3 | 0.599 | 0.754 | 0.677 | 0.006 |
| scarf32 | 622 | 1 | 0.614 | 0.759 | 0.686 | — |
| ssl_semantics_to_nrc_context | 200 | 3 | 0.497 | 0.690 | 0.593 | 0.010 |
| ssl_semantics_to_nrc_context | 400 | 3 | 0.535 | 0.698 | 0.617 | 0.010 |
| ssl_semantics_to_nrc_context | 622 | 1 | 0.549 | 0.713 | 0.631 | — |
| token_nrc32 | 200 | 3 | 0.473 | 0.604 | 0.538 | 0.007 |
| token_nrc32 | 400 | 3 | 0.481 | 0.617 | 0.549 | 0.010 |
| token_nrc32 | 622 | 1 | 0.491 | 0.633 | 0.562 | — |

![Learning curves](</home/nucrow/W/HiParis/Hickathon Work Codex/experiments/democracy_ssl_20261129/learning_curves.png>)

Complete label-budget results are in `learning_curve_summary.csv` and `results.csv`.

## Source differences

Scores below use the same globally calibrated predictions, restricted to each source. They are not separately normalized within a source. Consequently a source's CCC includes errors in that source's prediction mean and variance.

| Configuration | Source | Rows | Valence CCC | Arousal CCC | Mean CCC |
| --- | --- | --- | --- | --- | --- |
| direct_all | assemblee | 990 | 0.621 | 0.794 | 0.707 |
| direct_all | senat | 951 | 0.628 | 0.825 | 0.726 |
| direct_all | uk_commons | 853 | 0.549 | 0.607 | 0.578 |
| direct_all | us_congress | 934 | 0.692 | 0.856 | 0.774 |
| direct_extra_trees | assemblee | 990 | 0.659 | 0.817 | 0.738 |
| direct_extra_trees | senat | 951 | 0.646 | 0.849 | 0.748 |
| direct_extra_trees | uk_commons | 853 | 0.560 | 0.591 | 0.575 |
| direct_extra_trees | us_congress | 934 | 0.774 | 0.864 | 0.819 |
| ensemble_manual_oof_simplex | assemblee | 990 | 0.677 | 0.824 | 0.750 |
| ensemble_manual_oof_simplex | senat | 951 | 0.667 | 0.850 | 0.758 |
| ensemble_manual_oof_simplex | uk_commons | 853 | 0.590 | 0.615 | 0.603 |
| ensemble_manual_oof_simplex | us_congress | 934 | 0.780 | 0.877 | 0.829 |
| ssl_fr_semantics_to_punctuation_style | assemblee | 990 | 0.403 | 0.716 | 0.559 |
| ssl_fr_semantics_to_punctuation_style | senat | 951 | 0.364 | 0.708 | 0.536 |
| ssl_fr_semantics_to_punctuation_style | uk_commons | 853 | 0.386 | 0.504 | 0.445 |
| ssl_fr_semantics_to_punctuation_style | us_congress | 934 | 0.515 | 0.771 | 0.643 |
| ssl_semantics_to_nrc_context | assemblee | 990 | 0.544 | 0.690 | 0.617 |
| ssl_semantics_to_nrc_context | senat | 951 | 0.510 | 0.698 | 0.604 |
| ssl_semantics_to_nrc_context | uk_commons | 853 | 0.471 | 0.484 | 0.478 |
| ssl_semantics_to_nrc_context | us_congress | 934 | 0.574 | 0.809 | 0.691 |

The source-only control scores 0.191 / 0.177 (mean 0.184). Source information alone does not explain the stronger models' aggregate performance. Nevertheless, the punctuation prevalence difference makes a single universal exclamation-to-arousal rule unreliable.

Training impurity importance in Extra Trees gives high valence weight to NRC lower tails and means, with negation-scope statistics also prominent. Arousal importance concentrates on exclamation markers, length, NRC-hit count, and selected SVD directions. These importances describe the fitted trees; correlated features share or substitute for one another, so the values do not establish causal effects. `training_feature_importance.csv` and the family-removal ablations below provide the detailed evidence.

## Ensembles and selection

The direct-tree ensemble averages standardized predictions from all-feature ridge, Extra Trees, and LightGBM. Other fixed equal-weight ensembles combine a direct model with NRC pretexts, DAE32, or token NRC latents. The regularized simplex ensemble fits nonnegative weights summing to one, separately for V and A, using only manual out-of-fold predictions. A second cross-fit supplies its internal training diagnostic. Neither fixed ensemble weights nor fitted weights use proxy values.

Manual-OOF fitted weights:

| Member | Valence weight | Arousal weight |
| --- | --- | --- |
| direct_all | 0.244 | 0.207 |
| direct_extra_trees | 0.471 | 0.314 |
| direct_lightgbm | 0.191 | 0.177 |
| ssl_semantics_to_nrc_context | 0.077 | 0.000 |
| dae32 | 0.000 | 0.163 |
| token_nrc32 | 0.018 | 0.139 |

The manual-weighted ensemble exceeds the simple direct ensemble by only 0.0008 mean CCC. Their paired 95% cluster-bootstrap difference interval is [-0.0012, 0.0027], which includes zero. The proxy set therefore does not establish that adding the latent members improves on the simpler ensemble. Retain both candidates; the direct ensemble is a useful practical default.

The supplied file contains a usable full-test prediction for every evaluated configuration. The strongest candidates for a submission should be judged by their V and A scores individually, their source behavior, and the uncertainty intervals, rather than treating a small difference in the average as decisive.

## Calibration and verification

For unbounded predictions p, the initial calibration is μ + σ(p − mean(p))/SD(p). If clipping to [0,1] changes either requested moment, a monotone clipped affine map is solved numerically to match both. This uses only the supplied means and SDs. No proxy target values are needed for calibration.

The primary score calibrates the 3,728 prediction rows before comparing them to the rescaled proxy file, as requested. The operational check instead calibrates all 372,812 test rows and then evaluates the proxy subset. Its mean CCC appears in the final column of the complete table. Saved submission CSVs use the full-test calibration.

Every scored prediction was checked for the requested population moments. An independent implementation checked CCC against Pearson correlation multiplied by the moments-only agreement factor; the maximum discrepancy was 4.97e-15. Submission files were read back and checked for unique, correctly ordered IDs, finite values, [0,1] bounds, and means and SDs within 1e-8. Each contains exactly 372,812 rows in the original test order.

The cluster bootstrap uses 500 paired resamples of normalized-text groups. Intervals address sampling uncertainty of this internal proxy set. They do not address disagreement between proxy and the unknown hidden labels, uncertainty in the supplied hidden moments, or the full effect of choosing among many tested configurations.

## Complete configuration results

| Configuration | Probe dimensions | Valence CCC | Arousal CCC | Mean CCC | Full-test calibration mean CCC |
| --- | --- | --- | --- | --- | --- |
| ensemble_manual_oof_simplex |  | 0.701 | 0.830 | 0.766 | 0.766 |
| ensemble_direct_trees |  | 0.700 | 0.830 | 0.765 | 0.765 |
| direct_extra_trees |  | 0.685 | 0.820 | 0.752 | 0.752 |
| direct_lightgbm |  | 0.665 | 0.822 | 0.744 | 0.744 |
| ensemble_diverse |  | 0.667 | 0.817 | 0.742 | 0.742 |
| augment_all_ssl_semantics_to_nrc_context | 374 | 0.650 | 0.813 | 0.732 | 0.731 |
| augment_all_dae32 | 374 | 0.647 | 0.811 | 0.729 | 0.729 |
| augment_all_token_nrc32 | 374 | 0.646 | 0.812 | 0.729 | 0.729 |
| rbf_dae32 |  | 0.644 | 0.811 | 0.727 | 0.727 |
| ablation_all_without_glove | 292 | 0.648 | 0.801 | 0.725 | 0.724 |
| direct_all_wide_alpha | 342 | 0.644 | 0.805 | 0.724 | 0.724 |
| direct_all | 342 | 0.644 | 0.805 | 0.724 | 0.724 |
| ablation_all_without_length_punctuation | 313 | 0.638 | 0.803 | 0.720 | 0.720 |
| ensemble_direct_ssl_ae |  | 0.630 | 0.802 | 0.716 | 0.716 |
| ssl_semantics_to_all_derived_predicted_features | 164 | 0.641 | 0.772 | 0.707 | 0.707 |
| rbf_pca_all_32 |  | 0.608 | 0.801 | 0.704 | 0.704 |
| ablation_all_without_style | 267 | 0.630 | 0.778 | 0.704 | 0.704 |
| direct_all_without_nrc_context | 282 | 0.603 | 0.802 | 0.703 | 0.702 |
| augment_lexical_scarf32 | 92 | 0.638 | 0.764 | 0.701 | 0.701 |
| pca_all_64 | 64 | 0.599 | 0.789 | 0.694 | 0.694 |
| dae64 | 64 | 0.581 | 0.796 | 0.688 | 0.688 |
| scarf32 | 32 | 0.614 | 0.759 | 0.686 | 0.686 |
| ablation_all_without_tfidf | 214 | 0.581 | 0.782 | 0.682 | 0.681 |
| pca_all_32 | 32 | 0.564 | 0.782 | 0.673 | 0.673 |
| ssl_semantics_to_all_derived | 64 | 0.602 | 0.738 | 0.670 | 0.670 |
| ae64 | 64 | 0.546 | 0.791 | 0.669 | 0.668 |
| augment_lexical_dae32 | 92 | 0.566 | 0.768 | 0.667 | 0.667 |
| dae32 | 32 | 0.547 | 0.775 | 0.661 | 0.661 |
| family_mask_ae32 | 32 | 0.536 | 0.784 | 0.660 | 0.660 |
| pca_all_16 | 16 | 0.547 | 0.766 | 0.656 | 0.656 |
| direct_semantics | 178 | 0.554 | 0.741 | 0.647 | 0.647 |
| augment_lexical_ssl_semantics_to_nrc_context | 92 | 0.571 | 0.712 | 0.641 | 0.641 |
| ae32 | 32 | 0.515 | 0.765 | 0.640 | 0.640 |
| augment_lexical_ssl_semantics_to_punctuation_style | 76 | 0.558 | 0.721 | 0.640 | 0.640 |
| direct_tfidf | 128 | 0.556 | 0.719 | 0.638 | 0.637 |
| ssl_semantics_to_nrc_context | 32 | 0.549 | 0.713 | 0.631 | 0.631 |
| vae32 | 32 | 0.505 | 0.751 | 0.628 | 0.628 |
| direct_char_svd | 64 | 0.527 | 0.729 | 0.628 | 0.627 |
| dae16 | 16 | 0.477 | 0.762 | 0.619 | 0.619 |
| direct_glove_word | 114 | 0.521 | 0.715 | 0.618 | 0.618 |
| augment_lexical_token_dae32 | 92 | 0.511 | 0.718 | 0.615 | 0.614 |
| cca_semantics_nrc | 32 | 0.518 | 0.699 | 0.608 | 0.608 |
| pca_semantics_64 | 64 | 0.498 | 0.710 | 0.604 | 0.604 |
| direct_word_svd | 64 | 0.498 | 0.703 | 0.601 | 0.600 |
| ssl_semantics_to_nrc_context_predicted_features | 60 | 0.555 | 0.639 | 0.597 | 0.597 |
| augment_lexical_token_nrc32 | 92 | 0.520 | 0.673 | 0.596 | 0.596 |
| ablation_style_length_only | 104 | 0.446 | 0.746 | 0.596 | 0.596 |
| token_nrc32 | 32 | 0.519 | 0.672 | 0.596 | 0.595 |
| ssl_semantics_to_punctuation_style | 16 | 0.473 | 0.712 | 0.592 | 0.592 |
| direct_glove_nrc | 82 | 0.510 | 0.658 | 0.584 | 0.584 |
| kmeans_distances32 | 32 | 0.501 | 0.662 | 0.582 | 0.582 |
| ssl_linear_glove_word_nrc | 32 | 0.535 | 0.622 | 0.578 | 0.578 |
| ssl_fr_semantics_to_punctuation_style | 16 | 0.434 | 0.711 | 0.572 | 0.572 |
| pca_semantics_32 | 32 | 0.458 | 0.673 | 0.566 | 0.565 |
| token_moments200 | 200 | 0.449 | 0.679 | 0.564 | 0.563 |
| pca_semantics_16 | 16 | 0.442 | 0.650 | 0.546 | 0.546 |
| ssl_glove_to_nrc | 16 | 0.455 | 0.636 | 0.546 | 0.546 |
| ablation_length_punctuation_only | 29 | 0.384 | 0.702 | 0.543 | 0.543 |
| direct_glove | 50 | 0.436 | 0.642 | 0.539 | 0.539 |
| token_mean50 | 50 | 0.438 | 0.640 | 0.539 | 0.539 |
| token_dae32 | 32 | 0.394 | 0.677 | 0.536 | 0.535 |
| ssl_glove_to_nrc_predicted_features | 32 | 0.465 | 0.604 | 0.534 | 0.534 |
| ssl_linear_glove_nrc | 32 | 0.419 | 0.647 | 0.533 | 0.533 |
| direct_lexical_context | 60 | 0.481 | 0.556 | 0.519 | 0.519 |
| ssl_semantics_to_punctuation_style_predicted_features | 12 | 0.414 | 0.617 | 0.516 | 0.515 |
| direct_nrc | 32 | 0.410 | 0.501 | 0.455 | 0.455 |
| ssl_fr_semantics_to_punctuation_style_predicted_features | 12 | 0.357 | 0.550 | 0.453 | 0.453 |
| zero_shot_ssl_semantics_to_all_derived |  | 0.267 | 0.451 | 0.359 | 0.359 |
| zero_shot_linear_glove_word_nrc |  | 0.382 | 0.292 | 0.337 | 0.337 |
| zero_shot_nrc_tail |  | 0.423 | 0.250 | 0.336 | 0.336 |
| zero_shot_ssl_fr_semantics_to_punctuation_style |  | 0.256 | 0.408 | 0.332 | 0.331 |
| zero_shot_linear_glove_nrc |  | 0.365 | 0.279 | 0.322 | 0.321 |
| zero_shot_ssl_semantics_to_punctuation_style |  | 0.206 | 0.432 | 0.319 | 0.318 |
| zero_shot_nrc_mean |  | 0.373 | 0.255 | 0.314 | 0.314 |
| zero_shot_ssl_glove_to_nrc |  | 0.356 | 0.260 | 0.308 | 0.308 |
| zero_shot_ssl_semantics_to_nrc_context |  | 0.347 | 0.265 | 0.306 | 0.306 |
| zero_shot_nrc_median |  | 0.339 | 0.239 | 0.289 | 0.289 |
| source_only | 4 | 0.191 | 0.177 | 0.184 | 0.184 |

The additional 200/400/622-label fits are all preserved as individual rows in `results.csv`, with subset seeds in their configuration names. `learning_curve_summary.csv` aggregates them without omitting unsuccessful methods. Failed intermediate writes and a resumed CPU run do not count as evaluated models; final scores use complete, verified predictions only.

## Practical next experiments

**Highest priority:** keep the Extra Trees and shallow LightGBM controls, and retain word/character SVD plus NRC/context and punctuation/length features. Their combination already uses complementary signals. Use the manual-OOF ensemble as a candidate whose weights were chosen independently of proxy.

**For further self supervision:** use task-balanced decoders for lexical sentiment, negation scope, exclamation/question restoration, and discourse cues, with separate source-aware losses. Treat decoded scores as features alongside the original coordinates. Forbid every explicit surrogate of a masked target from the input, including character n-grams and punctuation-derived context windows. A successful pretext requires both high reconstruction quality and a demonstrated downstream gain over the corresponding raw-feature control.

**For sequential token modeling:** test a small CNN or GRU initialized from scratch over frozen GloVe, using contiguous text windows. Mask tokens or punctuation and predict NRC/context targets from the remaining context. Include order-aware negation and intensification tasks. Compare against the same pooled token moments, since a model can otherwise appear to help only by recovering statistics already cheaply available. No pretrained contextual encoder is required.

**For reliable selection:** repeat the strongest two or three representations under multiple initialization seeds and use a fresh, balanced human evaluation batch before more proxy-driven tuning. Additional manual annotation should target valence disagreements, negated positive words, emotionally intense but lexically neutral excerpts, and source/language coverage. Those examples address gaps that reconstruction of average lexical scores cannot resolve.

## Files and reproduction

- `results.csv`: every primary evaluation, plus strict-overlap and full-test-calibration checks.
- `source_results.csv`, `bootstrap_ci.csv`, and `paired_bootstrap_deltas.csv`: subgroup scores and uncertainty.
- `learning_curve_summary.csv`: all label-budget aggregates.
- `models/`: fitted ridge heads, tree models, encoder state dictionaries, PCA/CCA/clustering models, and ensemble weights.
- `predictions/`: raw predictions in original test order and manual out-of-fold predictions. A suffix such as `_n400_s2027` identifies the manual-label subset fit.
- `compact_latents/`: representations for every manual/proxy evaluation row, joined by ID.
- `full_latents/`: full-corpus DAE64, SCARF32, and NRC/context-pretext coordinates, in the row order of `meta.parquet`.
- `submissions/`: globally calibrated candidate CSVs in the supplied submission schema.
- `verification.json`, `environment_versions.json`, and the source manifests: validation and provenance.

The scripts are executable Python programs, with dependencies listed in `requirements.txt`. `prepare.py` accepts the original project through the `DEMOCRACY_DATA_ROOT` environment variable and otherwise uses the fingerprint-verified remote caches. `token_prepare.py` requires an English text view or the supplied French translation map and GloVe assets. Run preparation, `baselines.py`, `neural.py`, token preparation/model fitting, `supplement.py`, `extensions.py`, `matched_controls.py`, `evaluate.py`, `compare_ensembles.py`, and `finalize.py` in that dependency order. The corpus requires substantial temporary storage and memory; large reproducible intermediate arrays were removed after use to fit the provided container. Recreate those arrays before rerunning a stage that consumes them. `export_latents.py` reconstructs tabular latents from saved checkpoints without reading labels.

`predict_from_features.py` regenerates direct tree/ridge candidates from a supplied feature CSV or Parquet and the saved models. For example, from this experiment directory:

```bash
python predict_from_features.py ../../x_test_final.csv --model ensemble_direct_trees --output candidate.csv
```

The exact package versions used are in `environment_versions.json`; fitted Python model files should be loaded with a compatible environment. The original feature descriptions are in the supplied `Features_dictionary_EN_FR.xlsx` and `Feature families.md`. The precomputed SVD setup follows `tfidf_svd/README.md`.

Method references: [denoising autoencoders](https://icml.cc/2008/papers/592.pdf), [SCARF](https://arxiv.org/abs/2106.15147), [Deep Sets](https://arxiv.org/abs/1703.06114), and [official GloVe distribution](https://huggingface.co/stanfordnlp/glove/tree/main).
