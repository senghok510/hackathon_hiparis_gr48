# Self-supervised Valence / Arousal: experiment report

All numbers are **Lin's CCC against `y_test_1pct_mock_rescaled.csv`** (3,728 test rows). Every prediction is first
rescaled to the known moments (V: 0.485 ± 0.081, A: 0.518 ± 0.079), so CCC ≈ Pearson r here.
"10k" is a second, **independent check set**: the 10,000 proxy rows of `sample_x_test_with_proxy.csv` (disjoint from the mock;
7 rows that overlap the manual labels are dropped), with proxy linearly rescaled to the same moments.

Unless stated otherwise, the supervised step is a **ridge probe trained on the 622 manual labels**. Ridge α is picked by
5-fold CV Pearson on the manual labels only, so proxy is never used for training or tuning.
A second protocol, **[proxy300]**, trains the ridge on 300 random mock rows and scores the other 3,428 (mean of 20 draws).
It measures how linearly decodable the target is from a representation; it is not a submission method.

## TL;DR

| Model | mock V | mock A | **mock mean** | 10k mean |
|---|---|---|---|---|
| Zero-shot `nrc_V_mean` / `nrc_A_mean` | 0.372 | 0.255 | 0.314 | 0.266 |
| Ridge, all 342 raw features | 0.610 | 0.801 | 0.705 | — |
| Ridge, all features **rank-gauss transformed** ("rg") | 0.659 | 0.811 | 0.735 | 0.724 |
| rg + pretext latent (GloVe mean → NRC stats) | 0.679 | 0.823 | 0.751 | 0.738 |
| rg + token-transformer SSL latent | 0.681 | 0.829 | 0.755 | 0.745 |
| rg + token latent + 2 pretext latents | 0.695 | 0.839 | 0.767 | 0.753 |
| Kernel ridge (RBF), rg + token latent | 0.696 | 0.838 | 0.767 | 0.754 |
| KRR, rg + token latent + MLM-only token latent | 0.700 | 0.839 | 0.770 | 0.755 |
| Ensemble `ens_b` (5 probes, see §6) | 0.705 | 0.838 | 0.771 | 0.756 |
| **Ensemble `ens_e`** (4 probes, both token latents, see §6) | **0.711** | **0.838** | **0.775** | **0.762** |

- **Gain over rg:** paired bootstrap on mock + 10k (13.7k rows) gives `ens_e` +0.038 [95% CI +0.035, +0.042],
  `krr_rg_tok` +0.031 [+0.028, +0.034] and `rg_tok` +0.021 [+0.019, +0.023].
  These CIs only cover sampling of the eval rows. They do not cover the luck of which 622 rows were labelled,
  which is probably the bigger source of variance.
- **Submission file:** `results/submission_ens_e.csv` (372,812 test rows, rescaled to the exact target moments over the full test set).
  `submission_ens_b.csv` / `submission_ens_d.csv` are runner-ups.
- **Biggest single lever:** rank-gauss preprocessing of the existing features (+0.03).
  After that, the two self-supervised components that clearly help are the **token-level transformer** (+0.02) and the
  **pretext-model bottleneck latents** (+0.015). They stack: +0.03 together, and +0.038 in the final ensemble.
- **Labels, not features, are the bottleneck.** With the same features and 2,500 proxy labels instead of 300, CCC rises
  from 0.76 to 0.815 (§7). The 622 manual labels are worth roughly 300 proxy labels.

## 1. Setup and data notes

- Work ran on the GPU box under `/workspace/va` (scripts are mirrored in `scripts/`).
  Features: 342 = families A, B, D, F, G, H plus E and I (TF-IDF SVD), joined by id. 1,242,708 rows (train + test).
- Text: `text_en` = `clean_text` for English rows, opus-mt translation for French rows (`translation/text_en_french_rows.parquet`).
- **Re-tokenized every row with the GloVe recipe** (`[^\W\d_]+`, plus punctuation tokens): 102M tokens, mean 82 per row.
  Re-computed GloVe means match family D for **100%** of English rows and **~88%** of French rows.
  The French mismatches come from translation differences, as already noted in `GLOVE_procedure.md`.
- **The 10k "sample_x_test_with_proxy" rows are TRAIN-split ids**, not test ids (despite the file name).
  They are disjoint from the mock, and 7 of them overlap the manual-label rows.
- The mock's rescaling is exactly linear (raw ↔ rescaled Pearson = 1.0).
- proxy per-source means differ (A: UK 0.547 vs US 0.498; V: US 0.509 vs UK 0.466), and the manual labels show the same ordering.
  An explicit source one-hot adds nothing on top of the features (0.7348 vs 0.7346), because the features already encode the source.
- All pretext / SSL models are trained **excluding** every row whose text appears in the manual or mock sets,
  so every probed row is out-of-sample for them.

## 2. Baselines

Ridge on 622 manual labels, raw features, by family:

| Family | mock mean | [proxy300] |
|---|---|---|
| A (length / punctuation) | 0.536 | 0.511 |
| B (NRC VAD stats) | 0.463 | 0.465 |
| D (GloVe-50 mean) | 0.529 | 0.570 |
| E (word TF-IDF SVD) | 0.600 | 0.597 |
| F (native cues) | 0.390 | 0.455 |
| G (en lexicon densities) | 0.425 | 0.397 |
| H (ctx features) | 0.449 | 0.449 |
| I (char TF-IDF SVD) | 0.622 | 0.618 |
| source one-hot only | 0.184 | 0.196 |
| ALL raw | 0.705 | 0.693 |
| **ALL rank-gauss** | **0.735** | **0.736** |

Top univariate correlations with proxy:
- **V:** `nrc_V_q10` +0.42, `nrc_V_mean` +0.37, `nrc_V_min` +0.36.
- **A:** `char_tfidf_svd_03` −0.56, `glove_mean_28` +0.50, `exclamation_present` +0.47, `period_density` −0.47.
  Arousal is largely a punctuation / register signal; valence is lexical.

Probe-side variants on rank-gauss ALL:

| Variant | mock mean |
|---|---|
| ridge | 0.735 |
| kernel ridge RBF | 0.743 (A 0.820) |
| PLS | 0.734 |
| ridge + SIF-300 + lexicon-induced feats | 0.743 (V 0.683) |
| pseudo-label distillation (ridge teacher → MLP student on 1.2M unlabeled rows) | 0.736, no gain |

## 3. Category 1: features turned into prediction targets (pretext tasks)

**Method:** hide a feature group, predict it from non-leaking groups with a GPU MLP (… → 128-d bottleneck → targets).
Each task is then used three ways:
- **zero-shot:** a single predicted target taken directly as V or A;
- **preds:** the vector of predicted targets as probe features;
- **latent:** the 128-d bottleneck as probe features.

"rg +" means appended to the rank-gauss ALL features.

**Bug found and fixed (v2):** the punctuation and exclamation tasks first overfit badly. Validation r peaked at ~0.7
after epoch 1, then fell to ~0.33, because the model memorized heavily duplicated short texts ("All right!" × 8k).
v2 deduplicates training texts and keeps the best-validation epoch. Numbers below are v2 where it exists.

| Pretext task (inputs → targets) | pretext val r | zero-shot | latent alone | **rg + latent** | rg + preds |
|---|---|---|---|---|---|
| `nrc_from_glove`: D (GloVe-50 mean) → B (32 NRC stats) | ~0.78 | V .359 / A .254 | 0.651 | **0.753** (V .683, A .823) | 0.739 |
| `cross_from_sem`: D + E + SIF-300 → all of A, B, F, G, H (164) | ~0.77 | V .376 / A .429 | 0.688 | 0.749 | 0.729 |
| `nrc_from_sem`: D + E + SIF → B + H + lexical G (92) | ~0.86 | V .372 / A .271 | 0.643 | 0.747 (v1) | 0.735 |
| `excl_from_content_fr`: content (no punctuation) → `!` stats, trained on French rows only, applied to all | ~0.66 | **A .508** | 0.592 | 0.745 | 0.742 |
| `punct_from_content`: content → 33 punctuation stats | ~0.67 | A .438 | 0.636 | 0.746 | 0.734 |
| `excl_from_content_all` | ~0.74 | A .413 | 0.625 | 0.737 | 0.737 |
| `ques_from_content` | ~0.69 | A .207 | 0.594 | 0.736 (v1) | 0.733 |
| `nrc_from_nonlex`: SIF over **non-NRC words only** → NRC stats (lexicon-masked distant supervision) | ~0.59 | V .222 / A .299 | 0.564 | 0.741 | 0.739 |
| `excl_from_nonlex_fr` | ~0.64 | A .430 | 0.483 | 0.737 | 0.736 |
| Multi-view **CCA** (content / style / lexicon) | — | best single variate V .39 / A .42 | 0.60–0.64 | 0.737–0.739 | — |

Takeaways:
- **The bottleneck latents help; the predicted values much less.** The best two latents (GloVe→NRC, semantics→all) add
  about +0.015, confirmed on 10k: `rg_ptzglove` 0.738 vs rg 0.724.
  The "GloVe mean → NRC" latent is a learned nonlinear re-encoding of family D that rg already contains linearly,
  so its gain is a real pretext effect.
- **Best zero-shot arousal signal: "exclamatory content"** (French-trained `!` predictor applied to all rows):
  CCC_A 0.51 vs 0.26 for raw `nrc_A_mean`.
  As a submission it is far below the probes, but it shows that a transfer-from-French pretext recovers arousal from
  content alone in English, where `!` is nearly absent (0.3% of rows vs 25% in French).
- Valence pretexts (NRC from semantics) barely beat raw NRC as zero-shot predictors (0.37 → 0.38).
  Lexicon-masked distant supervision (`nonlex`) is weaker still. Valence information is mostly in the lexicon itself.
- Linear CCA adds nothing: its variates are linear in features that ridge already sees.

## 4. Category 2: unsupervised latents

### 4a. Tabular (all 342 features, rank-gauss)

| Latent | alone (manual) | [proxy300] | rg + latent |
|---|---|---|---|
| PCA 16 / 32 / 64 / 128 | 0.705 / 0.706 / 0.710 / 0.697 | 0.715 / 0.712 / 0.705 / 0.675 | — |
| AE 32 / 64 | 0.642 / 0.680 | 0.658 / 0.692 | 0.737 / 0.737 |
| swap-noise DAE 64 / 128 | 0.667 / 0.719 | 0.691 / 0.727 | 0.737 / 0.738 |
| VAE 32 | 0.627 | 0.647 | 0.735 |
| masked-feature AE 64 | 0.698 | 0.710 | 0.739 |
| family-dropout AE 64 / 128 | 0.681 / 0.703 | 0.698 / 0.708 | 0.738 / 0.738 |

None beat the rank-gauss input itself (0.735), and appending them is within noise (+0.002–0.004).
Compressing the features we already have does not create new information for the probe.

### 4b. Token-level (per-token GloVe vectors)

| Representation | alone | [proxy300] | appended |
|---|---|---|---|
| SIF-300 (GloVe-300, SIF weights a=1e-3, 1st PC removed) | 0.596 | 0.617 | raw ALL + SIF: 0.714 |
| plain GloVe-300 mean | 0.602 | 0.611 | 0.711 |
| SIF-50 (≈ family D) | 0.530 | 0.575 | — |
| Lexicon induction: MLP GloVe-300 → NRC VAD at word level (CV r V .67 / A .52 / D .59), applied to all 400k words, then text stats | zero-shot V .385 / A .316 (deviation-weighted mean) | 0.415 | rg + SIF + lex: 0.743 |
| **Token transformer SSL `base`** | **0.733** (10k 0.730) | 0.733 | **rg + tok: 0.755** (10k 0.745) |
| `base`, `!`/`?` hidden at inference | 0.724 | 0.724 | 0.752 |
| `cl` (= base + SimCSE dropout-contrastive loss) | 0.735 (10k 0.727) | 0.730 | 0.751 (10k 0.742) |
| `mlmonly` (ablation: MLM loss only) | 0.705 (10k 0.703) | 0.704 | 0.757 (10k 0.745) |
| `base24k` (same as base, 2× training steps) | 0.742 (10k 0.733) | 0.736 | 0.753 (10k 0.743) |

**Token transformer `base`:** trained from scratch, 19M parameters, 4 layers, d=256.
- Input: frozen GloVe-300 embeddings + learned residual embeddings for the top-30k words.
- Training: 12k steps × 128 sequences (≈ 1.5 epochs of 1M unique texts), ~22 min on the RTX 4070.
- Self-supervised losses:
  1. MLM over the top-30k vocabulary;
  2. NRC-VAD regression for masked lexicon words;
  3. **punctuation restoration**: in 50% of sequences all `!` and `?` are deleted, and the model predicts for each
     remaining token whether it was followed by `!` / `?`;
  4. distillation of the 342 rank-gauss text-level features from the pooled state.
- Latent: [CLS ; mean-pool], 512-d.

This latent alone matches all 342 hand-made features. It is also the component that carries the largest gain in every
combination. No pretrained transformer is involved (only GloVe and NRC, which the dataset itself already uses).

## 5. Semi-supervised / probe tricks that did not help

- Pseudo-label distillation (ridge teacher → MLP student on all unlabeled rows): 0.736 vs 0.735.
- PLS instead of ridge: same.
- Source one-hot: same.
- SimCSE contrastive term: its loss collapsed to ~0 within ~1k steps (dropout-only views are trivially separable here),
  and the latent was no better.
- Raw (non-rank-gauss) features as the base: −0.03.

## 6. Final combinations

`rg` = rank-gauss ALL, `tok` = token SSL latent, `ptz` = latents of `nrc_from_glove` + `cross_from_sem`,
`krr` = RBF kernel ridge.

| Config | mock V | mock A | mock mean | 10k mean | Δ vs rg (bootstrap 95% CI) |
|---|---|---|---|---|---|
| rg | 0.659 | 0.811 | 0.735 | 0.724 | — |
| rg_krr | 0.666 | 0.821 | 0.744 | 0.730 | +0.006 [.005, .008] |
| rg_sif_lex | 0.683 | 0.804 | 0.743 | 0.734 | +0.010 [.007, .012] |
| rg_ptzglove | 0.679 | 0.823 | 0.751 | 0.738 | +0.014 [.012, .016] |
| rg_tok | 0.681 | 0.829 | 0.755 | 0.745 | +0.021 [.019, .023] |
| rg_tok_ptz | 0.695 | 0.839 | 0.767 | 0.753 | +0.030 [.027, .033] |
| krr_rg_tok | 0.696 | 0.838 | 0.767 | 0.754 | +0.031 [.028, .034] |
| rg_tok_ptz_sif_lex | 0.692 | 0.832 | 0.762 | 0.752 | +0.028 [.025, .032] |
| krr_rg_tok_ptz_sif_lex | 0.707 | 0.821 | 0.764 | 0.745 | +0.023 [.019, .028] |
| ens_b = mean of z-scored {rg_tok_ptz, krr_rg_tok, krr_rg_tok_ptz, rg_tok_ptz_sif_lex, krr_rg_tok_ptz_sif_lex} | 0.705 | 0.838 | 0.771 | 0.756 | +0.034 [.031, .037] |
| rg_mlm (MLM-only token latent) | 0.682 | 0.831 | 0.756 | 0.745 | +0.021 [.019, .024] |
| rg_tok_mlm_ptz | 0.693 | 0.838 | 0.765 | 0.754 | +0.030 [.028, .034] |
| krr_rg_tok_mlm | 0.700 | 0.839 | 0.770 | 0.755 | +0.032 [.029, .036] |
| rg_tok_mlm_cl_ptz | 0.699 | 0.838 | 0.768 | 0.755 | +0.032 [.029, .035] |
| ens_d = ens_b + {rg_tok_mlm_ptz, krr_rg_tok_mlm} | 0.708 | 0.840 | 0.774 | 0.760 | +0.037 [.034, .040] |
| **ens_e** = mean of z-scored {rg_tok_mlm_ptz, krr_rg_tok_mlm, krr_rg_tok_ptz_sif_lex, rg_tok_ptz_sif_lex} | **0.711** | **0.838** | **0.775** | **0.762** | **+0.038 [.035, .042]** |
| ens_e24 = ens_e with `base24k` in place of `base` | 0.710 | 0.837 | 0.773 | 0.759 | +0.036 [.033, .039] |
| ens_f = ens_e ∪ ens_e24 (8 members) | 0.713 | 0.838 | 0.775 | 0.762 | +0.039 [.036, .042] |

`ens_e` and `ens_f` are tied within noise. `ens_e` is the recommended submission (fewer parts);
`submission_ens_f.csv` is there too.
Training the token model twice as long improves its standalone latent (0.733 → 0.742) but not what it adds on top of
the features, so more SSL steps are not the next lever.

Model selection used the mock, so the mock numbers of the top rows are slightly optimistic. The 10k column is the honest one.

## 7. Ceiling analysis: labels vs representation

Ridge trained on n random proxy-mock rows, scored on the rest (8 draws):

| n proxy labels | rg | rg + tok |
|---|---|---|
| 100 | 0.668 | 0.690 |
| 300 | 0.738 | 0.761 |
| 1000 | 0.779 | 0.797 |
| 2500 | 0.796 | 0.815 |

The manual-622 probe (0.755 for rg + tok) sits at about the proxy-300 level. The manual labels are coarse (0.1 steps;
46% of valence labels are exactly 0.5) and only partly aligned with proxy.
Three ways to make the remaining progress:
1. more or better labels, e.g. a cleaner annotation protocol, or more annotators averaged;
2. using proxy labels for training. This is a policy question for you: it would be worth about +0.04;
3. representations in which V/A are more linear. That is what the SSL components did (+0.02 at every label budget).

## 8. MLM-only ablation: what the token model's losses buy

Same architecture and schedule as `base`, but with the auxiliary losses switched off: no VAD regression, no
punctuation restoration, no feature distillation.

- **Standalone, the auxiliary losses matter:** latent alone 0.733 (`base`) vs 0.705 (`mlmonly`), and similarly on 10k.
- **Next to the 342 features, they don't:** rg + `base` 0.755 vs rg + `mlmonly` 0.757, both 0.745 on 10k.
  The auxiliary heads mostly re-encode information the hand-made features already carry. The feature-distillation head
  literally predicts them. The *complementary* signal comes from plain masked-token modelling over GloVe inputs.
- **The two latents are partly complementary.** Using both in one probe (`krr_rg_tok_mlm`) or ensemble (`ens_e`) is
  better than either alone.

## 9. Recommendations

1. **Always rank-gauss (quantile → normal) the features before any linear probe.** This is free and worth +0.03.
   Many density features are zero-inflated and heavy-tailed, and ridge on 622 rows is sensitive to that.
2. **Keep the token-level SSL encoder** (`tok_ssl.py`): MLM + VAD + punctuation restoration + feature distillation,
   from scratch on GloVe inputs. It is the strongest single self-supervised component.
   An MLM-only twin adds complementary signal. Training twice as long did *not* add beyond the features (§6).
   Diversity (different objectives) helped more than scale.
3. **Keep the pretext bottleneck latents** of `nrc_from_glove` and `cross_from_sem`. They are cheap (~2 min each) and
   consistently +0.01–0.015. When building pretext tasks on this data, **always deduplicate texts**: the short
   repeated interjections otherwise get memorized and wreck the punctuation and exclamation tasks.
4. **Things to drop:**
   - tabular autoencoders / VAEs / PCA on the existing features;
   - linear CCA;
   - pseudo-label distillation;
   - contrastive (dropout-view) objectives;
   - source one-hot.
   None moved the needle.
5. **The arousal side is in good shape (~0.84). Valence (~0.71) is where gains remain**, and it is label-limited.
   If more annotation is possible, valence labels on a finer scale would pay off most.
   Today 46% of manual valence labels are exactly 0.5, which wastes much of the signal.
6. For the submission, use the full-test-set rescale (already done in `final.py`). Ensembles of z-scored probes are
   slightly better than any single probe and less sensitive to which probe overfits the 622 rows.

## 10. Reproduce

Scripts in `scripts/` (paths assume `/workspace/va` on the GPU box). Run in this order:
1. `prep.py`: CSV → parquet.
2. `tokens.py`: token stream.
3. `tokfeat.py`: SIF and lexicon induction.
4. `baselines.py`.
5. `latent_tab.py`: PCA / AE family.
6. `pretext.py [task …]` + `pretext2.py` (`nonlex.py` first), then `eval_pretext.py`.
7. `cca.py`.
8. `tok_ssl.py --tag base` (variants via `--w_*` flags; `--infer_only` re-extracts latents from a checkpoint).
9. `final.py cfg4.json` (ens_e) / `cfg5.json` (ens_f): fits the combos, ensembles, bootstrap, and writes the
   submissions. Each call also saves every probe's predictions to `results/preds_<cfg>.npz` on the box, so new
   ensembles don't need a refit. Runtime is ~15 min, CPU-only.

Every scored run is appended to `results/results.jsonl`.

Practical notes about the GPU box:
- The overlay disk is 32 GB and was at 94% at the end (my `/workspace/va` is ~9 GB, `/workspace/hick` 7.5 GB,
  `/workspace/democracy_ssl_20261129` ~5 GB). It filled up twice during this work.
- Another job (`token_models.py`, `neural.py` from `/workspace/democracy_ssl_20261129`) was sharing the GPU early on.
  I didn't touch it.
- I deleted the raw CSV copies and the TF-IDF parquets inside `/workspace/va/data` (they are merged into
  `feat/feats.parquet`, and the originals are on your machine).
