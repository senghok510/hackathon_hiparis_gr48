# Self-supervised representations and pretext tasks: results

Session of 2026-11-28, evening; updated 2026-11-29 morning (known test moments, manual labels: section "UPDATE" right below). Code and outputs are in `work/ssl/`. Nothing was submitted to the leaderboard.

## UPDATE 2026-11-29: known test moments, re-evaluation, and the 622 manual labels

Everything below replaces the numbers in §0–§6, which were scored with the old protocol (moments estimated from the
n probe labels). The old sections are kept unchanged further down for reference. Old raw outputs:
`results_old_protocol/`.

### U0. Protocol (now used by every script through `evalkit.py`)

- Hidden-test moments are known: **V mean 0.485 / SD 0.081, A mean 0.518 / SD 0.079.**
- Every prediction is mapped **affinely** onto those moments. Full-test files use the mean/SD over all 372,812 test
  ids (`known_files.py`, as a submission would be built). Probes use the mean/SD over the 3,728 mock rows (a 1%
  random sample, so the difference is < 0.001).
- The score is Lin's CCC against `validation/y_test_1pct_mock_rescaled.csv` (the mock, affinely rescaled to
  the same moments).
- With matched moments, **CCC equals Pearson r**. Only the ranking and the *shape* of a prediction matter now.
- Two shape variants are reported next to the plain affine ("linear") output:
  - "gauss": ranks mapped to normal scores;
  - "shaped": ranks mapped onto the quantiles of the training labels.

**Effect of the change.** Every probe gains 0.003–0.008, because the moments are no longer estimated from *n*
labels. All rankings between methods are unchanged. The big change is for the label-free files, whose output scale
was previously a guess.

### U1. Label-free files on the full test set (`known_files.py` → `results_known_files.txt`)

| file (no labels unless noted) | V | A | V by parliament (AN SEN UK US) | A by parliament (AN SEN UK US) |
|---|---|---|---|---|
| v2 `out/pred_test_v2.csv` | 0.607 | 0.727 | .678 .641 .476 .609 | .747 .776 .424 .726 |
| **v3 `out/pred_test_v3_candidate.csv`** | **0.627** | **0.767** | .696 .663 .510 .599 | .764 .795 **.514 .806** |
| **v3 translation-free** `out/pred_test_v3_translation_free.csv` | **0.626** | **0.766** | .698 .663 .502 .600 | .770 .801 .493 .798 |
| team `two_feature_moments.csv` (pair + isotonic, fitted on proxy train rows) | 0.616 | 0.757 | .671 .636 .450 .628 | .794 .820 .404 .726 |
| team `two_feature_rescaled.csv` (current LB file; LB 0.54 / 0.60) | 0.596 | 0.731 | .670 .624 .453 .590 | .786 .812 .343 .651 |

- The label-free v3 now beats the team's best candidate on both targets (+0.011 V, +0.010 A) without using any
  label.
- v3 is much better on UK and US arousal; two_feature is better on the two French chambers. A blend of the two
  rankings is an obvious, untested next step.
- **Output shape is a lever.** v3 writes Gaussian-shaped output. The same composite mapped *linearly* (sum of
  z-scores) scores **V 0.630, A 0.786** on the same rows (`results_manual_post.txt`, "v3 lin"), i.e. +0.02 on arousal.
  - Raw single features are the opposite: `tok_pexcl_sum` gets 0.540 linear and 0.657 Gaussian, because "!" counts
    are mostly zero.
  - Caveat: these shape gains are measured against **the proxy's** shape (proxy arousal is right-skewed, skew 0.28–0.32).
    Whether the hidden target has the same shape can only be checked on the leaderboard (same ranking, two shapes).

### U2. Zero-shot scores and probes trained on proxy-pool labels (known-moment CCC; linear output)

| label-free score (mock) | linear | gauss |
|---|---|---|
| v2_V / v3 V composite | 0.615 / **0.630** | 0.607 / 0.628 |
| v2_A / v2_A + tok_pexcl_sum / v3 A composite | 0.740 / 0.772 / **0.786** | 0.721 / 0.760 / 0.769 |

| proxy-pool probe, mock CCC | V n=100 | 200 | 400 | 1000 | A n=100 | 200 | 400 | 1000 |
|---|---|---|---|---|---|---|---|---|
| ridge, raw 214 | 0.496 | 0.553 | 0.600 | 0.629 | 0.779 | 0.798 | 0.813 | 0.827 |
| ridge, baseline (raw 214 + TF-IDF 128 + v2 indicators) | 0.590 | 0.649 | 0.679 | 0.710 | 0.799 | 0.827 | 0.847 | 0.862 |
| ridge, v2 indicators only | 0.625 | 0.634 | 0.652 | 0.668 | 0.755 | 0.777 | 0.785 | 0.793 |
| ridge, baseline + pretext | 0.602 | 0.656 | 0.683 | 0.712 | 0.813 | 0.837 | 0.854 | 0.867 |
| ridge, baseline + token (`tm_*`, `tok_*`) | 0.588 | 0.655 | 0.692 | 0.727 | 0.829 | 0.853 | 0.870 | 0.884 |
| ridge, baseline + native-text token | 0.593 | 0.660 | 0.693 | 0.725 | 0.831 | 0.853 | 0.873 | 0.885 |
| ridge, baseline + CPU-small token | 0.600 | 0.660 | 0.686 | 0.718 | 0.814 | 0.836 | 0.855 | 0.868 |
| ridge, baseline + token + SCARF-64 + AE-32 + pretext | 0.599 | 0.665 | 0.701 | 0.733 | 0.834 | 0.857 | 0.874 | 0.886 |
| ridge, SCARF-64 alone / AE-32 alone | 0.545 | 0.628 | 0.653 | 0.682 | 0.803 | 0.817 | 0.828 | 0.835 |
| LightGBM, baseline (6 draws) | – | 0.648 | 0.699 | 0.745 | – | 0.824 | 0.858 | 0.880 |
| LightGBM, baseline + token + SCARF-64 | – | 0.671 | 0.722 | 0.762 | – | 0.851 | 0.872 | 0.896 |
| **LightGBM, baseline + token + SCARF-64 + pretext** | – | **0.677** | **0.724** | **0.765** | – | **0.855** | **0.872** | **0.897** |

- In the SCARF / AE row, V is SCARF-64 alone and A is AE-32 alone.
- Raw files: `results_baselines.txt`, `results_pretext.txt`, `results_tab.txt`, `results_tok_*.txt`,
  `results_combo.txt`, `results_lgbm_known.txt`.
- Shaping probe output to the proxy training labels' quantiles never helps (−0.003 to −0.015). The linear ridge or
  LightGBM output is already the best shape.

### U3. The 622 manual labels (`build_manual.py`, `manual_eval.py` → `results_manual_s0_3.txt`, `results_manual_post.txt`)

**What the file is.**
- `work/manual_V_A_annotation.csv` is byte-identical to
  `annotations/proxy_622_20261129/proxy_annotations_622_merged.csv`, which sits in the folder of a proxy API annotation
  run (model `typesafe/proxy-1.14`, 5,598 calls, three prompts).
- The values are on a 0.1 grid. They correlate **0.966 (V) / 0.927 (A)** with the mean of the three proxy prompts, but
  match none of them exactly (≤ 79% identical after rounding). So they look like a human pass over proxy output.
- 11 of the rows are also proxy pool rows: r 0.98 (V), 0.91 (A).
- **Compliance:** if these labels were made with the proxy's outputs at hand, training on them carries the same Art. 7
  question as training on proxy itself. That is the team's call. Everything below is reported for both uses: training
  and validation.

**Scale and shape.**
- Manual V: mean 0.463, SD 0.162, skew 0.12. Manual A: mean 0.332, SD 0.205, skew 0.15. proxy pool A is more skewed
  (0.32).
- Because every output is mapped affinely onto the known moments, the labels' own mean/SD never reaches a
  prediction. A linear model trained on `a·y + b` gives the same ranking as one trained on `y`.
- What the labels can carry is ranking information, between-parliament offsets and shape. Each was tested:

| what the manual labels are used for | result on the rescaled mock |
|---|---|
| **validation set for label-free scores** | Ranking of 14 label-free scores by r with manual labels vs by mock CCC agrees: Pearson 0.95 (V), 0.97 (A). The manual set is a usable second validator (not independent of proxy, see above). |
| **training labels (ranking)** | Large gains, see the next table. |
| rank-normal transform of the labels before fitting | Neutral (+0.000 to +0.005 V, ±0.002 A). |
| **between-parliament offsets** (shift each parliament's mean prediction to the manual labels' parliament mean, shrunk with 50 pseudo-rows) | v3: V +0.008, A −0.006. Supervised models: −0.000 to −0.005. Not useful. |
| **output shape** (manual-label quantiles, or isotonic map prediction → manual label) | Quantiles: −0.008 to −0.015. Isotonic: −0.008 to +0.005. Linear output is best. |

- The labels disagree with proxy on parliament means. In SD units:
  - US arousal: manual **+0.04**, proxy pool −0.25, mock −0.25.
  - UK arousal: +0.25 / +0.37 / +0.37.
  - US valence: +0.22 / +0.36 / +0.30.
- So a proxy-based mock *cannot* validate offsets learned from the manual labels. If the hidden target sides with the
  manual labels on US arousal, the mock understates manual-trained models there.

**Supervised training on the manual labels** (known-moment CCC on the mock; *n* = 100/200/400 are 10 random
subsets, 622 = all; quantile-normal features fitted on pool rows, label-free):

| trained on manual labels | V n=100 | 200 | 400 | 622 | A n=100 | 200 | 400 | 622 | 10-fold r vs manual (V / A) |
|---|---|---|---|---|---|---|---|---|---|
| ridge, raw 214 | 0.490 | 0.541 | 0.590 | 0.615 | 0.748 | 0.769 | 0.786 | 0.796 | 0.573 / 0.773 |
| ridge, baseline | 0.597 | 0.643 | 0.681 | 0.695 | 0.768 | 0.796 | 0.814 | 0.826 | 0.649 / 0.785 |
| ridge, 29 label-free components (v2 scores, token zero-shot, pretext outputs) | **0.631** | 0.648 | 0.660 | 0.665 | 0.769 | 0.793 | 0.805 | 0.809 | 0.589 / 0.759 |
| ridge, v3 composites + v2 scores (4) | 0.625 | 0.632 | 0.634 | 0.633 | 0.760 | 0.764 | 0.766 | 0.767 | 0.563 / 0.709 |
| ridge, baseline + pretext | 0.618 | 0.652 | 0.686 | 0.699 | 0.781 | 0.807 | 0.824 | 0.835 | 0.658 / 0.794 |
| ridge, baseline + token | 0.605 | 0.651 | 0.697 | 0.715 | 0.796 | 0.822 | 0.838 | 0.848 | 0.663 / 0.802 |
| ridge, baseline + token + pretext | 0.616 | 0.656 | 0.701 | 0.718 | 0.802 | 0.825 | 0.840 | 0.850 | 0.667 / 0.804 |
| ridge, baseline + native-text token + pretext | 0.612 | 0.657 | 0.696 | 0.710 | **0.810** | **0.831** | **0.847** | 0.853 | 0.656 / 0.809 |
| ridge, baseline + token + pretext + SCARF-64 + AE-32 | 0.624 | 0.662 | 0.706 | 0.723 | 0.806 | 0.828 | 0.840 | 0.850 | 0.674 / 0.806 |
| LightGBM (7 leaves, 300 rounds), baseline | 0.600 | 0.658 | 0.693 | 0.712 | 0.744 | 0.793 | 0.823 | 0.839 | 0.691 / 0.774 |
| LightGBM, baseline + token + pretext | 0.621 | 0.681 | 0.718 | 0.734 | 0.786 | 0.820 | 0.843 | **0.855** | 0.719 / 0.800 |
| **LightGBM, baseline + token + pretext + SCARF-64 + AE-32** | 0.627 | **0.686** | **0.722** | **0.739** | 0.794 | 0.825 | 0.845 | **0.855** | **0.727** / 0.801 |
| *same ridge on proxy-pool labels:* baseline | 0.590 | 0.649 | 0.679 | 0.700 | 0.799 | 0.827 | 0.847 | 0.854 | – |
| *proxy-pool:* 29 label-free components | 0.636 | 0.639 | 0.651 | 0.663 | 0.794 | 0.806 | 0.816 | 0.820 | – |
| *proxy-pool:* baseline + token + pretext | 0.596 | 0.658 | 0.694 | 0.715 | 0.832 | 0.854 | 0.871 | 0.877 | – |

- **Label-source gap.**
  - For valence, the manual labels are worth as much as the same number of proxy labels (0.718 vs 0.715 at 622).
  - For arousal they are ~0.025 behind on this proxy-made mock (0.850 vs 0.877). That is expected, since the mock is
    proxy and the two disagree on parliament means (above).
- **Which supervised model, by label count.**
  - At *n* ≈ 100, re-weighting the label-free components is the best valence model.
  - From 200 labels on, LightGBM on the wide stack is best for valence.
  - Ridge or LightGBM with the token features is best for arousal.
- **Blends** (`results_manual_post.txt`). Weights are chosen by 10-fold CV on the manual labels; components are
  v3 (label-free), ridge and LightGBM on baseline + token + pretext.

  | blend | V mock (weights v3/ridge/lgbm) | A mock (weights v3/ridge/lgbm) | V by parliament (AN SEN UK US) | A by parliament (AN SEN UK US) |
  |---|---|---|---|---|
  | label-free v3 (linear composite) | 0.630 | 0.786 | .697 .667 .517 .597 | .787 .808 .521 .828 |
  | CV-weighted blend | **0.743** (0/.2/.8) | **0.859** (0/.6/.4) | .725 .678 .667 .822 | .852 .877 .708 .891 |
  | equal-weight blend of the three | 0.735 | 0.856 | | |

  The supervised models gain most on UK and US, which are exactly where the label-free scores are weakest.
- **In-sample caveat.** The 622 rows were not held out of the label-free self-supervised training.
  - The token model shows no in-sample advantage: its "!" output tracks the real "!" fraction r 0.656 on manual rows
    vs 0.663 on held-out pool rows.
  - The pretext LightGBMs do: "?" r 0.900 vs 0.859, extreme-negative 0.909 vs 0.815.
  - The tabular encoders were retrained with these rows held out (`box/tab_ssl2.py` → `data/tab_latents2.parquet`).
  - For a deployable manual-trained model, drop the pretext block (it adds ≤ 0.005 once token features are in) or
    retrain the pretexts with these rows held out.

### U4. Full-test file trained on the manual labels (`build_full.py`, `predict_manual.py` → `out/pred_test_manual_blend.csv`)

Local file only, never submitted. Its scores are in `results_manual_file.txt`.

**Recipe**
- **Features:** baseline (provided 214 + rebuilt TF-IDF SVD 128 + v2 indicators 30) + token-transformer features
  (`tm_*` / `tok_*`, 264), for all 372,812 test rows.
  - `build_full.py` rebuilds the baseline exactly like `eval_rows.parquet`. On the 3,728 mock rows the max
    difference is 2e-7.
  - The token features come from the box's `tokfeat_base_all.parquet`, exported as
    `data/tokfeat_base_all_tm16.parquet` with `tm_*` in float16. The training rows are rounded the same way.
- **Pretext block left out:** the manual rows were in pretext training, the hidden-test rows were not.
- **Preprocessing:** `evalkit.prep`, fitted on the proxy-pool rows' features only.
- **Models:** RidgeCV and LightGBM (7 leaves, 300 rounds, lr 0.03, seed 0), both trained on the raw labels of all
  622 manual rows.
- **Blend:** weights chosen by 10-fold CV Pearson on the manual labels, using z-scored out-of-fold predictions.
  - V: ridge .2 / LGBM .8 (CV r 0.720).
  - A: ridge .7 / LGBM .3 (CV r 0.810).
- **Output:** each component is z-scored over all test rows, blended, and mapped affinely onto V 0.485 / 0.081 and
  A 0.518 / 0.079 over all test rows. No row needed clipping (V range 0.22–0.82, A 0.31–0.76).

**Scores: known-moment CCC on the rescaled mock, mapped over all test rows**

| file | V | A | V by parliament (AN SEN UK US) | A by parliament (AN SEN UK US) |
|---|---|---|---|---|
| **`pred_test_manual_blend.csv`** | **0.737** | **0.856** | .709 .678 .665 .817 | .846 .873 .707 .891 |
| ridge component alone | 0.715 | 0.847 | | |
| LightGBM component alone | 0.728 | 0.855 | | |
| `pred_test_v3_candidate.csv` (label-free) | 0.627 | 0.767 | .696 .663 .510 .599 | .764 .795 .514 .806 |
| team `two_feature_moments.csv` | 0.616 | 0.757 | .671 .636 .450 .628 | .794 .820 .404 .726 |

- **Leaving out the pretext block costs little.** The U3 estimate with pretext was 0.743 / 0.859; without it the
  file scores 0.737 / 0.856.
- **Gaussian output shape is worse** (V 0.730, A 0.825), as before, so the file keeps the linear blend shape.
- **Correlation with the label-free files** over all test rows: V 0.76 / A 0.86 with v3, V 0.76 / A 0.84 with
  two_feature_moments.
- **Diagnostic only** (weight not chosen on the mock): mixing in z(v3) at w = 0.1–0.2 gives V 0.742–0.743 and
  A 0.857–0.858. That is ≤ +0.006, within selection noise, so the file does not include it.
- **Compliance:** the file trains on `manual_V_A_annotation.csv`, which is byte-identical to the proxy annotation
  run's merged file (U3). Whether it can be submitted is the team's call.
- **Translation:** the file uses our own opus-mt translation through the word TF-IDF and the English token model. A
  translation-free variant would use the native-text token model and drop the word TF-IDF, but it needs the box's
  native `tm_*` export.


## 0. Protocol (OLD, 2026-11-28; superseded by U0 above)

- **Scoring set:** the 3,728 proxy-labelled mock **test** rows (`validation/y_test_1pct_mock.csv`). proxy mean/SD there:
  V 0.477 / 0.160, A 0.298 / 0.237.
- **Probe labels:** *n* ∈ {100, 200, 400, 1000} rows are drawn from the 14,939 proxy-labelled **train** rows (the "pool":
  the 5k val set plus the 10k `sample_x_test`), 10 draws per *n*. Every method sees the same draws.
- **Probe:** features are quantile-normalised (fitted on pool features, no labels). Then `RidgeCV` (GCV over 29
  alphas) is fitted on the *n* rows. Test predictions are z-scored and mapped to the *n* rows' label mean/SD
  (ridge shrinks, and CCC punishes that). The score is **Lin's CCC** against proxy.
- **Label-free scores** are scored zero-shot. The sign is fixed a priori. We report Spearman, CCC with the mean/SD
  taken from 200 labelled pool rows, and the "oracle" CCC (ranks mapped onto the test label distribution).
- **No labels in training.** Every pretext model, autoencoder and transformer was trained on deduplicated TRAIN
  rows **minus the 15k pool rows**. Pool and test rows are therefore both out-of-sample for them.
- `evalkit.py` holds the protocol; `build_eval.py` builds `data/eval_rows.parquet` (pool + mock test, 214 provided
  features, 128 rebuilt TF-IDF/SVD, v2 indicators and v2 scores).

## 1. Baselines

| CCC on mock test | V n=100 | 200 | 400 | 1000 | A n=100 | 200 | 400 | 1000 |
|---|---|---|---|---|---|---|---|---|
| label-free v2 (`predict.py`), calibrated on n labels | 0.599 | 0.604 | 0.605 | – | 0.717 | 0.718 | 0.719 | – |
| ridge, raw 214 provided features | 0.490 | 0.550 | 0.598 | 0.628 | 0.776 | 0.794 | 0.811 | 0.826 |
| ridge, raw 214 + TF-IDF/SVD 128 | 0.510 | 0.597 | 0.636 | 0.675 | 0.776 | 0.808 | 0.832 | 0.851 |
| ridge, glove_mean 50 only | 0.302 | 0.393 | 0.437 | 0.483 | 0.628 | 0.649 | 0.675 | 0.692 |
| **ridge, "baseline" = raw 214 + TF-IDF 128 + v2 indicators** | 0.582 | 0.646 | 0.677 | 0.709 | 0.796 | 0.823 | 0.845 | 0.861 |
| LightGBM, baseline (6 draws) | – | 0.648 | 0.699 | 0.737 | – | 0.825 | 0.852 | 0.873 |

Baseline by parliament (ridge, n=400): V AN 0.73, SEN 0.69, **UK 0.63**, US 0.76; A AN 0.87, SEN 0.90, **UK 0.64**,
US 0.89.

## 2. Category 1: features turned into prediction goals (`pretext.py`, `pretext_eval.py`)

Each task masks one target feature together with its whole family, then predicts it from another "view" with
LightGBM (≤ 400k deduplicated train rows, early stopping on 5%). The views are:
- **English view:** everything computed on `text_en` that carries no punctuation information: GloVe means,
  word TF-IDF/SVD, NRC statistics, `ctx_*` and `en_*` without the punctuation columns.
- **GloVe only:** the 50 `glove_mean_*` columns (family D → family B, as suggested).

"!" is transcribed only in the two French chambers (23% of rows, against 0.2–0.3% in UK/US), so the "!" tasks
are trained on French rows only and then applied everywhere.

**Zero-shot: the predicted feature is a better V/A proxy than the feature itself** (Spearman on mock test;
columns are all, AN, SEN, UK, US):

| target feature → used as score for | raw feature | predicted from other views |
|---|---|---|
| NRC V q10 → V | 0.427 (0.43 0.48 0.38 0.38) | from GloVe: **0.493** (0.50 0.49 0.44 0.45) |
| NRC V mean → V | 0.421 | from GloVe: 0.416, from GloVe+TF-IDF: 0.423 |
| NRC A q90 → A | 0.257 | from GloVe: **0.354**; from GloVe+TF-IDF: 0.343 |
| NRC A mean → A | 0.243 | from GloVe: 0.288 |
| extreme-negative share → V (−) / A (+) | 0.395 / 0.364 | from GloVe+TF-IDF: **0.464 / 0.450** |
| negation density → V (−) | 0.348 | from English view: 0.388 |
| "?" share → A | 0.179 | from English view: **0.471** (0.45 0.54 0.22 0.46) |
| "!" share → A (trained on French rows) | 0.443 (0.62 0.69 0.05 0.06) | English view: 0.496 (0.72 0.77 **0.06 0.01**) |
| interruption cue → A (French rows) | – | 0.363 (US 0.58) |

- Smoothing a word-list feature through embeddings consistently helps. The predicted feature generalises to
  synonyms and drops lexical noise.
- **The "!" signal does not cross languages through averaged features.** The English-view "!" predictor is excellent
  on French rows (held-out pretext r = 0.81, Spearman with proxy arousal 0.72–0.77) but has ≈ 0 signal in UK/US.
  The family-masked autoencoder (§3) shows the same. The token transformer (§4) does transfer it.
- **As probe features** (13 pretext outputs):

| CCC | V n=100 | 200 | 400 | 1000 | A n=100 | 200 | 400 | 1000 |
|---|---|---|---|---|---|---|---|---|
| pretext outputs only | 0.526 | 0.541 | 0.554 | 0.559 | 0.654 | 0.665 | 0.679 | 0.690 |
| raw 214 + pretext | 0.523 | 0.580 | 0.619 | 0.644 | 0.798 | 0.816 | 0.830 | 0.844 |
| baseline + pretext | 0.592 | 0.651 | 0.680 | 0.711 | 0.808 | 0.832 | 0.852 | 0.866 |

  On top of raw features, pretext outputs add +0.02–0.03 (V) and +0.02 (A). On top of the full baseline they add
  only +0.01 (A at small n), because the v2 indicators already carry most of this information.

- **Debate-neighbour reactions** (the next turn being a short "!" heckle, applause, interruption) correlate with proxy
  arousal at only ρ ≈ 0.2, and only within the French chambers, against 0.65 for a row's own "!". They were not
  pursued as pretext targets.

## 3. Category 2a: tabular latents (`box/tab_ssl.py`, `latent_eval.py`)

Inputs: 214 provided + 128 TF-IDF/SVD + our `lx_*`/`r_*` columns (362 after dropping empty ones), quantile-normal.
Models were trained on 689k deduplicated train rows (GPU, 12 epochs each):
- **PCA** with 16/32/64 components;
- **AE**: MLP 362→512→256→k→…;
- **DAE**: VIME-style 30% swap noise, with reconstruction plus mask prediction;
- **SCARF**: contrastive, 40% swap-noise views, InfoNCE;
- **FMAE** (family-masked AE): each feature family (NRC, GloVe, punctuation, `en_*`, `native_*`, `ctx_*`, word
  TF-IDF, char TF-IDF, …) is hidden with p = 0.35 and reconstructed from the others. This is the generalised
  "feature as target" idea.

| CCC | V n=100 | 200 | 400 | 1000 | A n=100 | 200 | 400 | 1000 |
|---|---|---|---|---|---|---|---|---|
| PCA-16 alone | **0.554** | 0.605 | 0.626 | 0.641 | 0.786 | 0.800 | 0.812 | 0.816 |
| AE-32 alone | 0.458 | 0.524 | 0.557 | 0.581 | **0.800** | **0.813** | 0.827 | 0.834 |
| DAE-64 alone | 0.499 | 0.584 | 0.621 | 0.653 | 0.768 | 0.789 | 0.811 | 0.827 |
| SCARF-64 alone | 0.538 | **0.625** | **0.652** | **0.681** | 0.780 | 0.803 | 0.820 | 0.836 |
| FMAE-64 alone | 0.518 | 0.568 | 0.615 | 0.643 | 0.786 | 0.804 | 0.819 | 0.832 |
| *raw 214 (for comparison)* | 0.490 | 0.550 | 0.598 | 0.628 | 0.776 | 0.794 | 0.811 | 0.826 |
| baseline + SCARF-64 | 0.587 | 0.656 | 0.686 | 0.718 | 0.800 | 0.828 | 0.849 | 0.865 |
| baseline + AE-32 | 0.581 | 0.644 | 0.679 | 0.710 | 0.804 | 0.829 | 0.850 | 0.865 |

- Compact latents beat the raw features they were built from at small *n*: PCA-16 or SCARF give +0.06–0.07 V at
  n=100–200, and AE gives +0.02 A. This is the expected low-label regularisation effect.
- On top of the full baseline the gains shrink to ≤ +0.01. SCARF is the best tabular latent for valence, a plain
  AE for arousal.
- FMAE's reconstructions of a hidden family work as zero-shot proxies, much like the LightGBM pretexts:
  - NRC V q10 reconstructed from the other families: V 0.475;
  - "!" reconstructed: within French 0.73–0.77, UK/US ≈ 0.1.

## 4. Category 2b: token transformer trained from scratch (`box/tokenize_en.py`, `box/train_tok.py`, `box/extract_tok.py`)

**Model.**
- Input: `text_en` (English rows plus the opus-mt French translations), word-level vocab of 50k from train texts,
  0.3% UNK, 100M tokens.
- Architecture: 6 layers, d = 256, 8 heads, 17.8M parameters. Input = learned embedding + a trainable projection
  of a frozen GloVe-300 lookup. No pretrained network.
- Training: 16k steps × 256 sequences × 256 tokens (≈ 40 min on the 4070 Ti SUPER), on 686k deduplicated train
  texts with the eval ids held out.

**Self-supervised losses.**
- **MLM**: 15% of words masked, 80/10/10 split.
- **Punctuation restoration**: every sentence-final `.`, `!`, `?`, `...` is replaced by one `[EOS_P]` token in the
  input. A 4-way head is trained on **French-origin rows only**, where "!" is transcribed; a binary "?" head is
  trained on all rows.
- **Masked-NRC**: regress the NRC-VAD v2.1 values of masked words from context.

**Extracted features.**
- `tm_*`: mean-pooled final states; `tc_*`: the [CLS] state.
- `tok_pexcl` / `tok_pexcl_sum`: mean / total predicted P("!") over the hidden sentence ends.
- `tok_pq`: the same for "?".
- `tok_cV` / `tok_cA`: context-only NRC predictions. Every word is masked once across 7 passes, and the
  predictions are averaged.

**Zero-shot** (Spearman on mock test: all, AN, SEN, UK, US):

| score | all | AN | SEN | UK | US |
|---|---|---|---|---|---|
| `tok_pexcl_sum` → A (expected number of "!" sentences) | **0.679** | 0.765 | 0.801 | 0.262 | **0.701** |
| `tok_pexcl` → A | 0.632 | 0.735 | 0.770 | 0.154 | 0.529 |
| `tok_pq` → A | 0.523 | 0.597 | 0.645 | 0.221 | 0.425 |
| `tok_cA` → A | 0.436 | 0.440 | 0.477 | 0.179 | 0.558 |
| `tok_cV` → V | 0.357 | 0.255 | 0.175 | 0.428 | 0.616 |
| *for comparison:* raw `exclamation_present` → A | 0.445 | 0.622 | 0.691 | 0.053 | 0.060 |

The "!" restorer was trained only on French rows, yet it ranks **US Congress** arousal at 0.70. The averaged-feature
predictors in §2 could not: sequence context carries the "!"-propensity across the translation boundary. UK
Commons transfers less well (0.26).

**Probes:**

| CCC | V n=100 | 200 | 400 | 1000 | A n=100 | 200 | 400 | 1000 |
|---|---|---|---|---|---|---|---|---|
| `tm_*` (256) alone | 0.464 | 0.551 | 0.622 | 0.672 | 0.787 | 0.812 | 0.829 | 0.844 |
| `tm_*` + raw 214 | 0.521 | 0.592 | 0.650 | 0.685 | 0.815 | 0.843 | 0.860 | 0.875 |
| `tm_*` + baseline | 0.575 | 0.649 | 0.688 | 0.725 | 0.823 | 0.848 | 0.867 | 0.882 |
| `tc_*` + baseline | 0.565 | 0.642 | 0.676 | 0.712 | 0.810 | 0.840 | 0.857 | 0.875 |

**CPU-only variant** (`box/train_tok.py --device cpu --d 128 --layers 4 --seq 128 --bs 64`; 7.3M parameters, 35 min on
the 12 local cores, only 1,192 steps):

| | `tok_pexcl_sum` → A (all, AN, SEN, UK, US) | `tm_*` + baseline, A CCC n=100/200/400/1000 | V CCC n=100/200/400/1000 |
|---|---|---|---|
| GPU model (17.8M params, 16k steps) | 0.679 (0.77 0.80 0.26 0.70) | 0.823 0.848 0.867 0.882 | 0.575 0.649 0.688 0.725 |
| CPU model (7.3M params, 1.2k steps) | 0.666 (0.72 0.77 0.28 **0.78**) | 0.811 0.833 0.853 0.867 | 0.592 0.656 0.684 0.717 |

The "!" restorer is cheap to learn: a CPU-trained model keeps almost all of its zero-shot value. Swapped into the
label-free v3 arousal composite it gives mock test 0.804 / pool 0.817 Spearman, against 0.806 / 0.818 for the
GPU model. **The label-free v3 pipeline therefore does not need the rented GPU.** The GPU model's hidden states
are still worth about +0.015 more in probes.

**Translation-free native-text variant** (`box/tokenize_native.py`, `train_tok.py --dir /workspace/hick/tok_native`):
- Input: native `clean_text` (French stays French), 65k word vocab, GloVe-300 init wherever a word exists in GloVe
  (61% of the vocab).
- NRC targets: v2.1 for English words, the lexicon's own French translations for French words.
- Same losses as above; 15.3k steps.

**Domain-adversarial variant** (`--w_adv 0.3`): a gradient-reversal critic at the hidden sentence ends tries to tell
French-origin from English rows, so that the "!" head is pushed to transfer.

| model | `tok_pexcl_sum` → A (all, AN, SEN, UK, US) | `tm_*` + baseline, V CCC n=100/200/400/1000 | A CCC n=100/200/400/1000 |
|---|---|---|---|
| `text_en` (base) | 0.679 (0.77 0.80 0.26 0.70) | 0.575 0.649 0.688 0.725 | 0.823 0.848 0.867 0.882 |
| **native text, no translation** | **0.694** (0.79 0.84 0.24 0.75) | 0.585 0.657 0.691 0.723 | 0.827 0.850 0.871 0.884 |
| `text_en` + domain-adversarial | 0.658 (0.74 0.78 0.21 0.70) | 0.584 0.661 0.692 0.727 | 0.823 0.845 0.865 0.879 |

- **The translation is not needed.** The native model is at least as good, both zero-shot and as probe features. The
  French→English "!" transfer goes through what the languages share: GloVe-initialised words, names, numbers,
  punctuation and sentence structure.
- The adversarial critic did not help UK (0.21 vs 0.26). It is a negative result; the base recipe is kept.

## 5. Best stacks

| CCC on mock test | V n=100 | 200 | 400 | 1000 | A n=100 | 200 | 400 | 1000 |
|---|---|---|---|---|---|---|---|---|
| baseline (ridge) | 0.582 | 0.646 | 0.677 | 0.709 | 0.796 | 0.823 | 0.845 | 0.861 |
| baseline + token (`tm_*`, `tok_*`) | 0.580 | 0.652 | 0.690 | 0.726 | 0.825 | 0.849 | 0.869 | 0.883 |
| baseline + token + SCARF-64 | 0.585 | 0.658 | 0.698 | 0.731 | 0.826 | 0.850 | 0.870 | 0.884 |
| baseline + token + SCARF-64 + AE-32 + pretext | 0.585 | **0.659** | **0.698** | **0.732** | **0.829** | **0.852** | **0.871** | **0.885** |
| LightGBM baseline (6 draws) | – | 0.648 | 0.699 | 0.737 | – | 0.825 | 0.852 | 0.873 |
| **LightGBM baseline + token + SCARF-64** | – | **0.672** | **0.718** | **0.755** | – | **0.849** | **0.868** | **0.889** |
| ridge on 27 label-free components only: v2 scores and indicators, token zero-shot outputs, pretext outputs | **0.628** | 0.637 | 0.653 | 0.666 | 0.795 | 0.800 | 0.813 | 0.820 |
| ridge on v2's two scores only | 0.594 | 0.596 | 0.602 | 0.606 | 0.721 | 0.724 | 0.728 | 0.729 |

With only ~100 labels, re-weighting the 27 label-free components is the best valence option (0.628 vs 0.585 for
the wide stack). From 200 labels on, the wide stack wins, and for arousal it wins at every n.

By parliament (ridge, n=400), baseline → baseline + token:
- V: AN 0.727 → 0.734, SEN 0.688 → 0.674, **UK 0.627 → 0.664**, US 0.763 → 0.793;
- A: AN 0.872 → 0.885, SEN 0.896 → 0.904, **UK 0.643 → 0.723**, US 0.893 → 0.913.

## 6. Label-free composites (directly usable: no labels at all) (`results_labelfree_combos.txt`)

All components are rank-normalised and averaged with equal weights. No weight was fitted.

| label-free score | mock test Spearman (AN SEN UK US) | mock CCC, calibrated on 200 rows | oracle CCC | 15k pool Spearman |
|---|---|---|---|---|
| A: v2 (current `predict.py`) | 0.755 (0.77 0.83 0.42 0.76) | 0.718 | 0.734 | 0.773 |
| A: v2 + `tok_pexcl_sum` | 0.800 (0.81 0.86 0.43 0.79) | 0.757 | 0.779 | 0.807 |
| **A: v2 + mean[`tok_pexcl_sum`, "?" pred, extreme-neg pred, NRC-A q90 pred]** | **0.806** (0.80 0.86 **0.52** **0.84**) | **0.766** | **0.782** | **0.818** |
| V: v2 (current) | 0.589 (0.65 0.60 0.50 0.62) | 0.604 | 0.623 | 0.552 |
| V: v2 + context-NRC `tok_cV` | 0.557 | 0.553 | 0.557 | – |
| **V: v2 + mean[NRC-V q10 pred, −extreme-neg pred, −negation pred]** | **0.621** (0.67 0.62 0.54 0.62) | **0.625** | **0.634** | **0.582** |

About five variants per target were tried on the mock test; all are listed in the results file. The chosen
composites improve by the same amount on the 15k pool (+0.045 A, +0.03 V Spearman), so the gain is not selection
noise.

**End-to-end file:** `predict_v3.py` → `out/pred_test_v3_candidate.csv` (all 372,812 test ids, template format,
**not submitted**). Every rank transform is referenced to train rows. Scored on the mock rows:

| mock test | Spearman (AN SEN UK US) | CCC at v2's default hedge scale | CCC at the proxy's mean/SD |
|---|---|---|---|
| v2 valence (`out/pred_test_v2.csv`) | 0.589 (0.65 0.60 0.50 0.62) | 0.588 | 0.607 |
| **v3 valence** | **0.621** (0.67 0.62 0.54 0.62) | **0.607** | **0.627** |
| v2 arousal | 0.755 (0.77 0.83 0.42 0.76) | 0.475 | 0.728 |
| **v3 arousal** | **0.806** (0.80 0.86 0.52 0.84) | **0.510** | **0.767** |

The output scale still matters far more than the ranking for arousal: 0.51 at the hedge scale vs 0.77 at the proxy's.
Set it with `--a-scale M SD` once the scale is known.

**Translation-free v3** (`predict_v3.py --translation-free` → `out/pred_test_v3_translation_free.csv`):
- the "!" restorer comes from the native-text token model;
- the "?", extreme-negative and negation pretexts are retrained without our rebuilt word TF-IDF;
- v2 itself already uses no translation model.

| Spearman | mock test (AN SEN UK US) | 15k pool | mock CCC, calibrated on 200 rows |
|---|---|---|---|
| A: v3 default | 0.806 (0.80 0.86 0.52 0.84) | 0.818 | 0.766 |
| A: v3 with the CPU-trained `text_en` restorer | 0.804 (0.79 0.85 0.52 0.84) | 0.817 | 0.762 |
| **A: v3 translation-free** | **0.803** (0.80 0.86 0.50 0.83) | **0.814** | **0.763** |
| V: v3 default | 0.621 (0.67 0.62 0.54 0.62) | 0.582 | 0.625 |
| **V: v3 translation-free** | **0.618** (0.67 0.62 0.53 0.61) | **0.583** | **0.623** |

**No translation and no GPU:** a native-text model trained on CPU only (d = 128, 4 layers, 1,589 steps, 35 min) gives:
- a "!" restorer at A 0.553 overall (0.75 0.82 0.23 0.68): within each parliament it is fine, but its levels
  differ more between parliaments;
- inside the translation-free v3 composite, A Spearman **0.796** (mock) / **0.804** (pool), against 0.803 / 0.814
  with the GPU native model and 0.755 / 0.773 for v2.

So the fully clean route keeps about 85% of the arousal gain. Its `tm_*` + baseline probes reach V 0.577 / 0.652 /
0.686 / 0.717 and A 0.815 / 0.836 / 0.855 / 0.869. A test-set file for this variant was not written: it needs the
CPU model run over all 372k test rows, which takes about 1.5 h on CPU or 2 min on the GPU.

Dropping the translation costs ≤ 0.004. The end-to-end file `out/pred_test_v3_translation_free.csv` (372,812
unique ids, no NaN) scores on the mock rows:
- **valence:** Spearman 0.617, CCC 0.607 at the hedge scale, 0.626 at the proxy's scale;
- **arousal:** Spearman 0.804, CCC 0.512 at the hedge scale, 0.766 at the proxy's scale.

## 7. Caveats and compliance notes

- **proxy is a stand-in scorer.** Every number here measures agreement with proxy, not with the organisers' labels.
- **Translation dependence.** The base token transformer reads `text_en`, whose French half came from our own
  opus-mt run (a pretrained model, see the rules memo). The same holds for the word TF-IDF/SVD features in the
  English view. The native-text model and the no-TF-IDF pretexts remove this dependence at no measurable cost (§4,
  §6), so prefer `--translation-free`.
- **The GPU box is a rented vast.ai instance.** Earlier sessions flagged Art. 7 ter (no personal or paid GPU
  credits). Everything here except the transformer runs on CPU in minutes. The transformer took ~40 min on the
  GPU and would take several hours on 12 CPU cores at this size; a smaller one (d = 128, 4 layers) would be
  CPU-feasible.
- **The probes use proxy labels as stand-ins for team hand-labels.** They show what 100–1000 hand-labelled rows would
  buy with each representation. The label-free composites in §6 need no labels.
- A Codex agent was running a parallel self-supervised study in `work/experiments/selfsupervised_20261128/` at the
  same time. Its files were not touched.

## 8. Files

- `prep_data.py`: CSV → `data/{train,test}_{feats,text}.parquet`.
- `build_eval.py`, `evalkit.py`, `baselines.py`: the eval table, protocol and baselines.
- `pretext.py` / `box/pretext_box.py`, `pretext_eval.py`: Category 1. Models are in `data/pretext_*.txt` and
  `models/`; outputs are in `data/pretext_preds.parquet`.
- `box/tab_ssl.py` → `data/tab_latents.parquet`: PCA/AE/DAE/SCARF/FMAE.
- `box/tokenize_en.py`, `box/train_tok.py`, `box/extract_tok.py`: the token transformer. Checkpoint:
  `/workspace/hick/tok/ckpt_base.pt` on the box. Features: `data/tokfeat_base*.parquet`.
- `latent_eval.py`, `combo_eval.py`: scoring of any latent file and of the stacks.
- `predict_v3.py`: the label-free v3 candidate for the full test set (local CSV, never submitted).
- `results_*.txt`: raw outputs of every run above (re-scored with the known-moment protocol on 2026-11-29;
  the old-protocol outputs are in `results_old_protocol/`). `rerun_known.sh` re-runs all of them.
- 2026-11-29 additions: `known_files.py` (full-test files at the known moments), `known_lgbm.py` (LightGBM probes),
  `build_manual.py` (features of the 622 manual rows: `data/manual_rows.parquet`, `data/pretext_preds_manual.parquet`,
  `data/manual/tokfeat_*_manual.parquet`), `box/tab_ssl2.py` (SCARF/AE/PCA retrained with the manual rows held out),
  `manual_eval.py` (all manual-label experiments; `POST_ONLY=1` runs only the post-training section),
  `build_full.py` (baseline features of all test rows → `data/full_base.parquet`), `predict_manual.py` (the
  manual-label file `../out/pred_test_manual_blend.csv` and its components `data/full_manual_components.parquet`;
  log in `logs_predict_manual.txt`, scores in `results_manual_file.txt`).
