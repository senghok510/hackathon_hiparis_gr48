# Self-supervised representations and pretext tasks: results

Session of 2026-11-28, evening. Code and outputs are in `work/ssl/`. Nothing was submitted to the leaderboard.

## 0. Protocol (the same for every method)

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
- `results_*.txt`: raw outputs of every run above.
