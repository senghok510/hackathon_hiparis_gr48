# Self supervised representations for parliamentary valence and arousal

The strongest tested research readout combines the full feature table, the team's native lexicon/rule features, and a 32-dimensional redundancy-reduction latent: mock CCC **0.653 valence / 0.846 arousal** with 400 proxy labels. A branch using native SVD rather than the reconstructed translation cache reaches **0.642 / 0.846**. For a compact predictor, 32 prototype distances are a strong cheap candidate. Generic autoencoders and the current small token models do not beat the strongest tabular baselines. The choice of output scale remains a major part of CCC performance.

All sentiment-label fits below are **research simulations using proxy**. They are not eligible submission models under the stated restriction. The representation weights were learned without proxy target values and can be reused with permitted human labels. The existing submission pipeline was left unchanged.

## Evaluation and leakage controls

New pretraining uses **177,265 distinct training speeches**, sampled across the entire original training file. Text grouping lowercases Unicode word tokens and removes punctuation and spacing differences. Every proxy-labeled speech group is excluded from this new pretraining corpus.

The 10,000-row labeled sample supplies only the label-selection pool. Each readout fits either 200 or 400 distinct speech groups, equally divided among the four parliaments, with five different draws. The same draws are used for every representation. An additional training-domain holdout contains **4,340 rows**; the actual mock test contains **3,611 rows**. First, 61 repeated IDs between the legacy training-domain labeled sets were consolidated; then 716 rows whose groups overlap the label-selection pool were removed. Duplicate speeches remaining within an evaluation partition retain their original row weights; the bootstrap resamples text groups.

The pre-existing SVD vectorizers and v2 baseline retain their original unlabeled training history. Excluding labeled texts from the new pretraining corpus does not retroactively exclude them from those existing vectorizers. No sentiment target is supplied to any representation-training script. The legacy v2 configuration was previously explored against proxy, so it is an established exploratory reference rather than a pristine untouched baseline.

Ridge regularization is chosen by generalized cross-validation inside the selected training labels only, separately for each axis. With that alpha fixed, five-fold out-of-fold predictions on those same labels estimate an affine mean and spread correction; predictions are then clipped to [0,1]. Alpha selection is not nested inside the calibration folds, but neither alpha nor calibration uses either evaluation target set. Raw, uncalibrated CCC, Pearson, Spearman, and RMSE are also saved. The ± values below are **standard deviations across label draws**, not confidence intervals. Separate V and A scores are retained because the official aggregation between axes is unknown.

There are 67 evaluated representations or feature fusions. This is an exploratory comparison: several results were inspected while further controls were added. The mock set is independent of fitting, but it is not an untouched final model-selection set. One seed was used for each pretraining model; five label draws do not measure pretraining-seed uncertainty.

## Main results on the mock test

| Representation | 400 labels V CCC | 400 labels A CCC |
| --- | --- | --- |
| Existing v2 scores, calibrated | 0.591 ± 0.001 | 0.755 ± 0.002 |
| Supplied 214 features | 0.577 ± 0.004 | 0.826 ± 0.011 |
| Supplied + cached English SVD | 0.615 ± 0.005 | 0.840 ± 0.015 |
| Supplied + native SVD | 0.603 ± 0.008 | 0.838 ± 0.012 |
| All 342 + native lexicon and rules | 0.629 ± 0.003 | 0.844 ± 0.014 |
| Native 278 + lexicon and rules | 0.620 ± 0.003 | 0.841 ± 0.012 |
| 32 prototype distances, native SVD | 0.629 ± 0.012 | 0.828 ± 0.005 |
| PCA 32 | 0.557 ± 0.012 | 0.829 ± 0.012 |
| Autoencoder 32 | 0.482 ± 0.012 | 0.812 ± 0.006 |
| Autoencoder 64 | 0.530 ± 0.013 | 0.824 ± 0.006 |
| Family-masked autoencoder 32 | 0.525 ± 0.012 | 0.810 ± 0.008 |
| Variational autoencoder 32 | 0.501 ± 0.015 | 0.805 ± 0.010 |
| Family transformer 32 | 0.505 ± 0.011 | 0.809 ± 0.008 |
| Redundancy reduction 32 | 0.613 ± 0.015 | 0.791 ± 0.025 |
| Native redundancy reduction 32 | 0.619 ± 0.019 | 0.804 ± 0.015 |
| Supplied + redundancy reduction | 0.631 ± 0.008 | 0.836 ± 0.013 |
| Supplied + native redundancy reduction | 0.627 ± 0.008 | 0.835 ± 0.012 |
| All 342 + redundancy reduction | 0.642 ± 0.007 | 0.843 ± 0.016 |
| All 342 + native rules + redundancy reduction | 0.653 ± 0.004 | 0.846 ± 0.015 |
| Native 278 + rules + redundancy reduction | 0.642 ± 0.011 | 0.846 ± 0.013 |
| Native token DeepSets 32 | 0.467 ± 0.009 | 0.707 ± 0.005 |
| Native token CNN 32 | 0.457 ± 0.007 | 0.734 ± 0.004 |
| Native token transformer 32 | 0.505 ± 0.010 | 0.730 ± 0.009 |
| Token masking transformer 32 | 0.337 ± 0.026 | 0.649 ± 0.007 |

![Comparison of representations](benchmark.png)

| Representation | 200 labels V | 200 labels A | 400 labels V | 400 labels A |
| --- | --- | --- | --- | --- |
| Existing v2 scores, calibrated | 0.589 | 0.755 | 0.591 | 0.755 |
| Supplied 214 features | 0.527 | 0.804 | 0.577 | 0.826 |
| Supplied + cached English SVD | 0.571 | 0.815 | 0.615 | 0.840 |
| 32 prototype distances, native SVD | 0.603 | 0.816 | 0.629 | 0.828 |
| Redundancy reduction 32 | 0.588 | 0.770 | 0.613 | 0.791 |
| Supplied + redundancy reduction | 0.578 | 0.814 | 0.631 | 0.836 |
| Supplied + native redundancy reduction | 0.579 | 0.813 | 0.627 | 0.835 |
| All 342 + native rules + redundancy reduction | 0.605 | 0.821 | 0.653 | 0.846 |
| Native 278 + rules + redundancy reduction | 0.597 | 0.820 | 0.642 | 0.846 |

The existing fixed v2 output, with no new sentiment-label fit, scores V CCC **0.552** and A CCC **0.479**. Its two-score calibrated readout is the useful control for separating calibration gains from representation gains. Much of the apparent improvement over the fixed arousal output comes from learning the proxy scale.

## Turning observed features into prediction tasks

The tested targets are the entire NRC family B (32 statistics), context family H (28 statistics), and five punctuation or stage-direction indicators. Predictors use GloVe means alone, word SVD alone, or GloVe plus word SVD. The semantic input excludes character SVD and every supplied scalar punctuation feature. Word tokenization hides punctuation; the new native token encoders also strip punctuation before creating token IDs. Thus the exclamation task cannot simply read another exclamation statistic.

Ridge uses fixed alpha 100. The nonlinear alternative is a 128-unit hidden layer, a 32-unit bottleneck, and a target head, trained with mean squared error and early stopping on feature targets. Both the bottleneck and the predicted target vector are tested as representations. These feature targets contain fixed lexical human knowledge, so this is self supervision or weak supervision at the speech level, not the absence of all prior sentiment knowledge.

| Pretext representation | V CCC at 400 labels | A CCC at 400 labels |
| --- | --- | --- |
| glove_to_nrc_mlp_latent32 | 0.486 | 0.691 |
| glove_to_nrc_mlp_targets | 0.481 | 0.687 |
| glove_to_nrc_ridge_targets | 0.456 | 0.691 |
| semantic_to_context_mlp_latent32 | 0.509 | 0.661 |
| semantic_to_context_mlp_targets | 0.497 | 0.655 |
| semantic_to_context_ridge_targets | 0.516 | 0.697 |
| semantic_to_nrc_mlp_latent32 | 0.506 | 0.632 |
| semantic_to_nrc_mlp_targets | 0.499 | 0.618 |
| semantic_to_nrc_ridge_targets | 0.513 | 0.682 |
| semantic_to_punctuation_mlp_latent32 | 0.388 | 0.726 |
| semantic_to_punctuation_mlp_targets | 0.312 | 0.548 |
| semantic_to_punctuation_ridge_targets | 0.388 | 0.515 |
| wordsvd_to_nrc_ridge_targets | 0.432 | 0.693 |

Direct readouts require no proxy coefficient fitting: predicted NRC V/A means supply the axes, or predicted exclamation presence supplies arousal. Fixed-scale variants use the existing hedge means/SDs, V 0.49/0.12 and A 0.46/0.15, with normal scores referenced to unlabeled training predictions. These are inherited scale assumptions, not a guarantee about the organizers' targets.

| Fixed direct readout | V CCC | A CCC | V Pearson | A Pearson |
| --- | --- | --- | --- | --- |
| provided_nrc_raw | 0.179 | 0.082 | 0.329 | 0.268 |
| provided_nrc_fixed_hedge | 0.349 | 0.185 | 0.356 | 0.258 |
| glove_to_nrc_ridge_fixed_hedge | 0.364 | 0.241 | 0.374 | 0.329 |
| glove_to_nrc_mlp_fixed_hedge | 0.343 | 0.216 | 0.348 | 0.298 |
| semantic_to_nrc_mlp_fixed_hedge | 0.362 | 0.219 | 0.367 | 0.297 |
| semantic_nrcV_punctuationA_fixed_hedge | 0.362 | 0.236 | 0.367 | 0.362 |
| native_token_transformer_fixed_hedge | 0.340 | 0.224 | 0.347 | 0.303 |
| native_token_transformer_punctuationA_fixed_hedge | 0.340 | 0.293 | 0.347 | 0.422 |
| existing_v2_fixed_hedge | 0.552 | 0.479 | 0.574 | 0.743 |

Feature reconstruction and sentiment prediction are different objectives. For example, the semantic punctuation MLP achieves a mock-test exclamation ROC AUC of **0.948**, yet its five predicted indicators are a weak arousal representation compared with the full feature table. Its 32-dimensional hidden layer retains more useful information than the final five outputs. Likewise, a lower NRC reconstruction loss does not establish better speech-level affect.

The practical role of these models is to smooth noisy lexical statistics or add a nonlinear feature map. They do not create information absent from their input view. The strongest current direct, unfitted predictor remains the existing composite rather than a new NRC- or punctuation-prediction head.

An additional control adds the team's existing native `lx_` lexicon scores and procedural/negation-related rules to the readout inputs. These are cached label-free features plus the existing `rule_features` formulas, not newly fitted sentiment targets. Both the cached-English and native-SVD branches are tested with and without redundancy reduction. Their results distinguish a useful latent from simply having omitted cheap linguistic features from the baseline.

## Compact latent models

**Prototypes.** MiniBatchKMeans fits 32 centers on unlabeled standardized features; each speech becomes its 32 Euclidean distances to those centers. A 32-weight ridge readout then learns how speech types relate to each target. The native branch uses the 214 supplied features plus separate 32-dimensional French and English SVD blocks. An RBF conversion of the distances was also tested; it does not improve the main distance representation consistently.

**PCA and canonical correlation.** PCA with 16, 32, and 64 dimensions, a random 32-dimensional projection, and source/length controls establish a compression baseline. Regularized linear CCA aligns a semantic view (GloVe and SVD) with NRC, framing, and context features. High agreement between views is not sufficient: the first canonical correlation is about 0.958, while its sentiment scores remain below the best prototype models.

**Autoencoders.** The dense encoder is 342 → 192 → 96 → latent, with GELU activations and a mirrored decoder. Latents of 16, 32, and 64 were tested. Standardization is fitted on unlabeled data and clipped at eight standard deviations. Reconstruction loss gives each feature family equal total weight. Denoising masks 25% of entries with small added Gaussian noise; family masking additionally removes whole families with probability 25%. The VAE uses a 32-dimensional mean representation and a KL coefficient of 0.01. Training runs for at most 20 epochs, with pretext-based early stopping.

**Family transformer.** Each of the eight feature families becomes a learned 64-dimensional token. A two-layer, four-head transformer pools these tokens through a 32-dimensional bottleneck and reconstructs the numeric table. It is trained from scratch, with family masking, for at most 25 epochs. No external transformer weights are used.

**Redundancy reduction.** A small encoder sees two feature-corrupted versions of each unlabeled speech. Its objective makes corresponding latent coordinates agree while discouraging redundant coordinates. The Barlow-style adaptation uses 32 dimensions, 30% entry masking, small Gaussian noise, off-diagonal weight 0.01, 80,000 unlabeled speeches, and 15 epochs. A separate native-SVD version controls for the cached translation branch. This objective retains useful valence information more successfully than straightforward reconstruction in this experiment. It still needs labels or an affective anchor to identify which direction is valence and which is arousal.

**Native tokens.** DeepSets, a two-layer width-three CNN, and a two-layer four-head transformer use native-language tokens, a vocabulary of 29,415 words, GloVe-50 initialization where available, and random initialization otherwise. They learn from 30,000 unlabeled speeches, using the 32 NRC statistics plus five punctuation cues as targets. Inputs retain the first and last 64 tokens; 15% token masking supplies noise. Mean/max pooling yields 32 coordinates. A separate, genuinely feature-target-free model reconstructs frozen token vectors at masked positions, uses 64-token inputs and five epochs, and reduces pooled hidden states to 32 coordinates with PCA.

These token results are limited-budget trials, with less pretraining data than the tabular models. GloVe vocabulary membership covers **99.4%** of English tokens but **75.6%** of French tokens in the evaluation texts. Membership also does not prove that a vector represents the French meaning of a homograph. Truncation is another limitation: **30.3%** of Congress excerpts exceed 128 tokens, and **53.9%** of Commons excerpts exceed the masking model's 64-token limit. The trials do not establish that sequence modeling is intrinsically unhelpful; they show that these small native models do not yet justify replacing the cheaper baselines.

## Robustness and uncertainty

The fixed first 400-label draw also exposes contextual failure cases. For `all342_plus_barlow32`, the Congress excerpt discussing catastrophes that **never happened** has predicted V 0.100 against proxy 0.734. The French idiom “Elle est pas mal, celle-là !” has predicted V 0.134 against proxy 0.684. These are examples of disagreement, not a measured causal explanation or independent human truth. `error_analysis.csv` contains the full texts and per-axis errors for that frozen readout. Predicting ordinary word-score averages does not itself teach a sequence model how negation changes the speech-level target.

With calibration labels from all four parliaments, the strongest readouts have the following per-parliament mock scores. Pooled CCC can conceal a weak source, so [the equal-weight mean of the four source CCCs](source_macro_summary.csv) is also saved as a sensitivity check; this is not assumed to be the official aggregation.

| Representation | Parliament | V CCC | A CCC |
| --- | --- | --- | --- |
| All 342 + native rules + redundancy reduction | assemblee | 0.620 | 0.846 |
| All 342 + native rules + redundancy reduction | senat | 0.565 | 0.871 |
| All 342 + native rules + redundancy reduction | uk_commons | 0.578 | 0.614 |
| All 342 + native rules + redundancy reduction | us_congress | 0.725 | 0.883 |
| Native 278 + rules + redundancy reduction | assemblee | 0.601 | 0.847 |
| Native 278 + rules + redundancy reduction | senat | 0.545 | 0.868 |
| Native 278 + rules + redundancy reduction | uk_commons | 0.585 | 0.632 |
| Native 278 + rules + redundancy reduction | us_congress | 0.709 | 0.880 |

The paired bootstrap below fixes one 400-label draw and resamples mock-test text groups 500 times. It measures evaluation-sample uncertainty, not uncertainty from choosing a winner among many methods. Positive intervals from this exploratory screen need fresh confirmation.

| Representation | Reference | V CCC difference, draw 0 | Text-cluster bootstrap 95% interval |
| --- | --- | --- | --- |
| 32 prototype distances, native SVD | Supplied + cached English SVD | +0.013 | [-0.009, +0.031] |
| All 342 + redundancy reduction | Supplied + cached English SVD | +0.028 | [+0.024, +0.033] |
| Supplied + native redundancy reduction | Supplied + cached English SVD | +0.018 | [+0.006, +0.030] |
| All 342 + native rules + redundancy reduction | Supplied + cached English SVD | +0.034 | [+0.029, +0.040] |
| Native 278 + rules + redundancy reduction | Supplied + cached English SVD | +0.024 | [+0.011, +0.037] |
| All 342 + native rules + redundancy reduction | All 342 + native lexicon and rules | +0.026 | [+0.023, +0.031] |
| Native 278 + rules + redundancy reduction | Native 278 + lexicon and rules | +0.027 | [+0.016, +0.038] |

The alternative proxy prompt uses a generic five-level rating scale. Its raw values are divided by four, while the main nine-level prompt's values are on the established zero-to-one scale. The comparison below uses the same **863 held-out speeches** under both prompts, with readouts still fitted only to main-prompt labels.

| Representation | V main / alternate | A main / alternate |
| --- | --- | --- |
| Supplied + cached English SVD | 0.614 / 0.589 | 0.830 / 0.696 |
| 32 prototype distances, native SVD | 0.621 / 0.587 | 0.806 / 0.666 |
| All 342 + redundancy reduction | 0.632 / 0.604 | 0.834 / 0.703 |
| Supplied + native redundancy reduction | 0.609 / 0.590 | 0.819 / 0.686 |
| All 342 + native lexicon and rules | 0.623 / 0.599 | 0.833 / 0.703 |
| All 342 + native rules + redundancy reduction | 0.640 / 0.613 | 0.837 / 0.708 |
| Native 278 + rules + redundancy reduction | 0.628 / 0.607 | 0.831 / 0.701 |

This is sensitivity to another prompt from the same model, not validation against an independent human gold standard. A gain on the main proxy target can disappear under another plausible rating convention.

For parliament transfer, 400 labels come from the other three parliaments, and prediction is tested on the omitted parliament's mock rows. Values average three draws. Unlabeled representation learning still includes all parliaments, so this tests missing calibration labels, not a completely unseen text domain.

| Representation | Held-out parliament | V CCC | A CCC |
| --- | --- | --- | --- |
| Supplied + cached English SVD | assemblee | 0.560 | 0.815 |
| Supplied + cached English SVD | senat | 0.503 | 0.838 |
| Supplied + cached English SVD | uk_commons | 0.467 | 0.513 |
| Supplied + cached English SVD | us_congress | 0.457 | 0.790 |
| 32 prototype distances, native SVD | assemblee | 0.504 | 0.822 |
| 32 prototype distances, native SVD | senat | 0.354 | 0.787 |
| 32 prototype distances, native SVD | uk_commons | 0.516 | 0.528 |
| 32 prototype distances, native SVD | us_congress | 0.513 | 0.684 |
| All 342 + redundancy reduction | assemblee | 0.579 | 0.820 |
| All 342 + redundancy reduction | senat | 0.515 | 0.839 |
| All 342 + redundancy reduction | uk_commons | 0.480 | 0.500 |
| All 342 + redundancy reduction | us_congress | 0.453 | 0.781 |
| Supplied + native redundancy reduction | assemblee | 0.560 | 0.807 |
| Supplied + native redundancy reduction | senat | 0.481 | 0.825 |
| Supplied + native redundancy reduction | uk_commons | 0.482 | 0.505 |
| Supplied + native redundancy reduction | us_congress | 0.404 | 0.752 |
| All 342 + native rules + redundancy reduction | assemblee | 0.600 | 0.827 |
| All 342 + native rules + redundancy reduction | senat | 0.537 | 0.843 |
| All 342 + native rules + redundancy reduction | uk_commons | 0.484 | 0.510 |
| All 342 + native rules + redundancy reduction | us_congress | 0.462 | 0.801 |
| Native 278 + rules + redundancy reduction | assemblee | 0.584 | 0.823 |
| Native 278 + rules + redundancy reduction | senat | 0.528 | 0.828 |
| Native 278 + rules + redundancy reduction | uk_commons | 0.474 | 0.518 |
| Native 278 + rules + redundancy reduction | us_congress | 0.440 | 0.745 |

## What to do next

1. **Keep the existing v2 predictor for a strictly speech-label-free submission.** The new direct feature-prediction heads do not replace it. Avoid treating a proxy-calibrated research score as a permitted submission score.
2. **If small human-labeled sets are allowed, prioritize a source-balanced 200–400-speech set and a simple readout.** Compare full-feature ridge including the native lexicon/rules, native prototype distances, and the feature table plus a redundancy-reduction latent on the same untouched human holdout. The native prototype model is a particularly cheap compact candidate at 200 labels; the augmented ridge models improve further at 400. No winner is established for the organizers' unknown labeling convention.
3. **Use feature prediction as auxiliary learning rather than the only target.** Predict entire missing feature families, and keep the bottleneck as well as the reconstructed statistics. For punctuation, residualize or stratify by source and speech length, then check within-source performance; recording conventions can masquerade as emotional intensity. Such residual targets are a proposed follow-up, not a completed experiment here.
4. **Improve token supervision and French vectors before enlarging a transformer.** Try in-domain French embeddings aligned through the available bilingual lexicon, histograms of token VAD scores, negation/contrast-aware pooling, and separate balanced auxiliary heads for valence, arousal, punctuation, and procedure. Use hierarchical chunk pooling to retain the middle of long speeches and match the weighted-chunk target instead of relying on head/tail truncation. Train these objectives from permitted data. These are targeted follow-ups suggested by the coverage and pretext-transfer results; length diagnostics are in `sequence_lengths.csv`.
5. **Keep affect-changing edits out of invariance objectives.** Removing a negation can reverse valence. Whole-family masking is safer than allowing one NRC statistic to copy its near-duplicate, but forcing two views to agree despite deletion of the only affective cue can also discard the desired signal. Contrastive agreement and reconstruction must be judged by held-out downstream performance.
6. **Calibrate for CCC deliberately.** CCC is `2 covariance / (prediction variance + target variance + squared mean gap)`. A good ranking can still score badly if its center or spread is wrong. Use permitted calibration labels and cross-fitted predictions; do not use evaluation target moments. An RMSE-optimal shrinkage factor is not automatically CCC-optimal.

An important input correction: the supplied `nrc_V_mean` and `nrc_A_mean` use **[0,1]**, as shown in the official dictionary and observed values. The team's local `lx_` lexicon implementation uses **[-1,1]** for its affect scores. Other family B columns include counts, fractions, and dispersions with their own units. The sentence in `Feature families.md` describing the underlying family B score coordinates as [-1,1] conflates those two representations. The dictionary was read without editing it.

## Artifacts and reproduction

- [All methods on both evaluation partitions](ALL_RESULTS.md), including every 200/400-label result.
- [Complete summary CSV](probe_summary.csv) and [individual draw metrics](probe_results.csv), including raw/calibrated CCC, Pearson, Spearman, RMSE, and source breakdowns.
- [Direct prediction results](direct_results.csv), [pretext diagnostics](pretext_results.csv), [paired bootstrap](paired_cluster_bootstrap.csv), [alternative prompt](alternate_prompt_results.csv), and [parliament transfer](source_transfer_results.csv).
- [Verification manifest](verification.json), [data manifest](data_manifest.json), [representation inventory](representation_inventory.csv), and training diagnostics in the JSON/log files.
- [Label-free encoder application](encode_features.py). `models/` holds representation weights; each `representations/` file's `e` array aligns with `eval_features` row IDs. Its `u` array is a model-specific unlabeled normalization reference, so token and tabular `u` rows must not be joined by position. The `probe_predictions_400.npz` file is research output and must not become a submission.

From this directory, in a Python environment with the packages recorded in `verification.json`:

```bash
python prepare.py
python baselines.py
python train_representations.py --stage tabular
python train_representations.py --stage tokens
python extra_representations.py
python native_prototypes.py
python native_barlow.py
python native_auxiliary.py
python masked_token_autoencoder.py
python direct_evaluation.py
python evaluate.py
python robustness.py
python pretext_diagnostics.py
python audit.py
python make_report.py
```

The reported token budgets are the CPU defaults: 30,000 speeches and six epochs for feature prediction, five epochs for token-vector reconstruction. A GPU run of the current general training script defaults to a larger budget and is a new experiment. The cached native SVD model and the supplied word/character SVD tables are prerequisites already present in the workspace. `prepare.py` builds portable pickles so data preparation and PyTorch training can use different Python environments when needed.

Example applying the native prototype encoder to new rows, without sentiment labels:

```bash
python encode_features.py --method native_kmeans32 --input /path/to/x.csv --output /path/to/latents.csv
```

For encoders that use the cached English SVD branch, add `--svd /path/to/svd_word.parquet /path/to/svd_char.parquet`.

All completed experiments ran locally. Automatic approval review rejected copying the prepared speech data to the supplied GPU host, so no experiment data was transferred there. No external inference or labeling API was called, no leaderboard submission was made, and existing predictors and outputs were preserved.

## Primary references

- [Denoising autoencoders, Vincent et al.](https://doi.org/10.1145/1390156.1390294): corrupted-input reconstruction as representation learning.
- [VIME, Yoon et al.](https://proceedings.neurips.cc/paper_files/paper/2020/file/7d97667a3e056acab9aaf653807b4a03-Paper.pdf): tabular self supervision using reconstruction and mask estimation. The models here use masking/reconstruction, not the complete VIME method.
- [Barlow Twins, Zbontar et al.](https://proceedings.mlr.press/v139/zbontar21a/zbontar21a.pdf): agreement and redundancy reduction across two corrupted views. The tabular adaptation above is a small custom implementation.
- [Deep canonical correlation analysis, Andrew et al.](https://proceedings.mlr.press/v28/andrew13.html): related nonlinear cross-view representation learning. The tested CCA here is linear and regularized.
- [NRC VAD resource](https://saifmohammad.com/WebPages/nrc-vad.html): word and multiword affect norms, which are distinct from speech-level affect targets.
