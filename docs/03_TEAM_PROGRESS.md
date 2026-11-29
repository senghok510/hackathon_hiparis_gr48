# Team progression to the annotated final blend

## Final method at a glance

The file `pred_test_v3_manual_blend.csv` is byte-identical to `pred_test_manual_blend.csv` in the original workspace. Its name can be misleading: **it is not a weighted mixture with the label-free v3 prediction file**. It is a supervised Ridge/LightGBM blend trained on the 622 annotation rows, using a feature matrix that incorporates earlier label-free indicators and a scratch-trained token encoder. Its recorded leaderboard scores are **V 0.63 / A 0.59**.

The team identifies the 622 labels as human annotations. An older source report alleged a matching merged file in a proxy-run folder, but that file is not available for verification in the supplied workspace and the team says the claim was never verified. The package therefore reports the team's provenance statement and does not infer a different label origin from a filename or an older assistant's claim.

The exact final feature matrix has **636 columns**:

- 214 supplied numeric features;
- 128 reconstructed translated-text word/character SVD coordinates;
- 30 engineered lexical, rule, student and composite indicators;
- 256 mean-pooled token hidden-state coordinates and eight token-model outputs.

The complete ordered list is in `configs/manual_feature_columns.json`. The final script's “372 baseline” log means 214+128+30, followed by 264 token features. `source` and metadata are not direct final-head columns, but several feature-producing students or language maps incorporate source information indirectly.

## Early lexical and rule baselines

The starting point was to interpret what the features encode rather than assume the largest representation would recover emotional axes automatically. Raw NRC means were useful controls but did not reliably capture excerpt-level stance, negation, argumentation or procedural politeness. A GloVe projection supplied another low-capacity semantic view.

The team built a native NRC scorer with separate English and French lexicon handling. English uses NRC VAD v2.1 unigrams and multiword expressions. French uses the NRC French translations, mapped to the corresponding English v2.1 score when available and a v1 fallback otherwise. This native scorer is distinct from the supplied English-view NRC features.

Corpus-frequency weighting uses `a/(a+p(w))` with `a=1e-4`, reducing the influence of frequent parliamentary terms. A short negation scope changes a hit's valence contribution to `-0.5*v`. Other indicators summarize polar valence, high arousal, lexical magnitude and lexicon coverage. Rules recognize floor-management formulas, procedural language, short exclamations and bare verdicts. Bare favorable/unfavorable verdicts can remain evaluative while receiving a low-activation interpretation; they are not all forced to neutral V.

The original label-free composites assign signs from linguistic meaning, rank-normalize indicators and average them. Later family balancing gives each evidence family one vote so that several correlated NRC coordinates do not overwhelm a single rhetoric or rule signal. The source code for signs and family grouping is in `archive/team/work/composites.py` and `family.py`.

## In-domain lexicon induction

The team trained separate English and French skip-gram word2vec models on unique parliamentary TRAIN texts. The recorded settings are vector size 200, window 8, minimum count 5, negative sampling 10, five epochs, eight workers and seed 2026. A RidgeCV map predicts NRC V/A word scores from the learned vectors and extrapolates to words missing from the seed lexicon. Existing seed scores are retained where available.

Excerpt scores then use frequency-weighted means and the same short negation adjustment. This component expands coverage with an in-domain lexical hypothesis. It does not provide contextual target labels. The induced lookup and word-frequency data needed by the final indicators are included in `models/team_v2/`; the full word2vec training source remains in `archive/team/work/induce_lexicon.py`.

## TF IDF students and native procedure view

The v2 route distills feature-based teacher scores into textual students. It trains word unigram/bigram hashing TF-IDF with `2**21` bins, nonnegative hashing and sublinear TF. A Ridge student with alpha 0.3 learns each V/A teacher; a logistic classifier with C=4 predicts exclamation presence. Text is prefixed with a source token. Student training deduplicates by source/text and excludes the proxy-labelled validation texts plus a 4% calibration holdout. It uses no sentiment label values from those excluded sets.

In parallel, native French and English word TF-IDF spaces use up to 30,000 terms, `min_df=3`, `max_df=.98`, sublinear TF and 32 SVD axes with seed 2026. The procedure component is selected by its strongest absolute association with the procedural regex density, then oriented toward argued speech. Per-language rank maps and the regex reference provide an alignment between languages. This native procedure representation is separate from the translated 64D family E.

The final v2 score combines family-balanced teachers, students, the induced lexicon and the aligned procedure component. Procedure-neutral V and calm A rules encode explicit linguistic assumptions. A fixed TRAIN reference is used for rank transforms, avoiding accidental re-centering of every incoming batch. The calibration holdout measures student outputs out of sample.

The configuration in `v2.py` was compared against the proxy during research. Consequently “label-free training” does not mean that model selection was independent of the proxy. The paper should use the narrower and accurate claim that its teachers/students were fitted without official or proxy sentiment targets.

## Pretext tasks and unsupervised representations

The team and the separate representation study investigated two complementary ideas: predict existing feature families from another view, and compress the feature/text data using self-supervision.

Feature-prediction tasks used GloVe alone or an English semantic view to reconstruct NRC statistics, extreme-negative share, negation, questions and exclamations. Entire target feature groups were excluded from the input where appropriate. Exclamation tasks were trained on French-origin rows because of transcript differences. Lexical denoising could help, but averaged-feature exclamation predictors transferred poorly to UK/US speech.

Tabular studies included PCA, autoencoders, denoising autoencoders, family-masked reconstruction and SCARF-style contrastive representations. The additional Codex study also tested variational and token-pooling encoders, CCA, kernel readouts, tree controls and ensembles. These studies provide evidence about representation usefulness, but their larger proxy-supervised diagnostic probes are not part of the final annotated model. Their original protocols and source code are archived separately.

The public history includes a PCA64 V score of 0.51, a DAE32 RBF A score of 0.52, and a direct Extra Trees A score of 0.55. Manually supervised multiview ensembles reached V 0.61. Compact feature reconstruction was therefore useful research, but it did not replace the broad feature basis in the best recorded V route.

## Token encoder trained from scratch

The key additional text representation is a randomly initialized Transformer encoder with a **frozen GloVe-300 lookup**, not an external pretrained sentence encoder. The base architecture has six layers, hidden size 256, eight attention heads and a 4d feed-forward layer. The input sums a learned word embedding, a learned projection of frozen GloVe-300 and positional embeddings. The recorded model has about 17.8 million trainable parameters.

The vocabulary uses the most frequent words from deduplicated TRAIN English-view texts plus punctuation and special tokens, with a 50,000-entry budget and minimum word frequency five. Each document's stored token sequence is capped at 1,024 tokens. Training samples windows of 255 tokens plus a CLS token. No supervised V/A excerpt labels fit this encoder.

Three losses train the encoder:

1. **Masked language modeling:** select 15% of word tokens, with 80% replaced by MASK, 10% random words and 10% retained, using tied output embeddings.
2. **Punctuation restoration:** replace dot/exclamation/question/ellipsis tokens by a shared EOS_P symbol. A four-way punctuation head is trained on French-origin rows; a binary question head is trained on all sources. The implementation matches these punctuation tokens wherever they occur, not an independently validated sentence-boundary detector.
3. **Masked NRC prediction:** for masked words in NRC, regress their V/A/D word scores from context. This predicts lexical properties, not the hidden excerpt-level target.

The total base loss is `MLM + punctuation_4way + question_binary + 4*NRC_MSE`. Training uses AdamW, learning rate 6e-4, betas (0.9,0.98), weight decay .01, gradient clipping at 1, 1,000 warmup steps and a cosine schedule. The recorded budget is 16,000 steps, batch size 256, or approximately 40 minutes on the original GPU. A time-based stop means the actual checkpoint step should be read from the checkpoint when available.

Training deduplicates TRAIN texts and excludes the approximately 15k proxy-pool IDs plus mock IDs. The later 622 annotation rows were not all excluded from this unlabeled training. This is distinct from training the encoder on their sentiment annotations. Stronger pretext in-sample behavior motivated excluding the separate pretext LightGBM block from the final head.

Inference keeps punctuation hidden. Windows cover the stored sequence and are aggregated by token count. Mean pooling includes non-PAD states, including CLS. The final head uses `tm_0..255`, not the 256 CLS-pooled `tc_*` coordinates. Eight scalar outputs summarize predicted exclamation, question and ellipsis probabilities, context-only NRC V/A/D, expected exclamation count and number of punctuation positions. Context NRC values mask each word once over seven passes.

The source includes English-view, native-language, CPU-small and domain-adversarial variants. The native-language route reduced translation dependence with similar proxy performance; the adversarial variant did not establish a Commons improvement. The final archived blend uses the English-view base features. The original base checkpoint could not be downloaded for this handover, but its exact full-test features and the annotation/pool features required by the head are included.

## Label-free v3 and what the final file does not include

The label-free v3 score combines v2 with denoised pretexts. For V it adds NRC-V q10, negative extreme-negative share and negative negation predictions. For A it adds token exclamation restoration, question prediction, extreme-negative share and NRC-A q90 prediction. Train-referenced Gaussian rank transforms standardize these components. It scored approximately **0.627 V / 0.767 A** on the required mock after calibration.

This is a distinct file, `pred_test_v3_candidate.csv`. Its recorded A leaderboard score of 0.41 used an older hedge scale, so it is not an equivalent comparison to fully calibrated files. The final annotated blend does not average this v3 prediction vector into its output. Some ingredients appear as features, and small post-hoc v3 blends were diagnostic only.

## Exact annotated final head

The 636 input features are assembled by ID. The 256 `tm_*` values are rounded to float16 in both training and full-test exports, then converted to float64 for preprocessing. The remaining scalar token outputs keep their stored precision. All baseline columns and token columns retain their historical order.

Median imputation, a 1,000-quantile Gaussian transformation and StandardScaler fit on the **14,939 pool rows' feature values only**. Their proxy targets do not enter this pipeline. Using a shared feature reference avoids fitting preprocessing on 622 annotations alone. In the package's compact NPZ, those pool target values are not present at all.

For each target:

- **RidgeCV** uses 29 logarithmically spaced alphas from 1e-2 to 1e5 and generalized cross-validation. Final alpha is approximately **562.3413 for V** and **1000 for A**.
- **LightGBM** uses regression objective, 300 rounds, seven leaves, learning rate .03, minimum leaf data 15, feature fraction .3, bagging fraction .8 every round, L2 penalty 10, seed 0 and deterministic row-wise training.
- **Blend selection** uses shuffled 10-fold KFold with seed 1 on the 622 annotations. Each model's pooled out-of-fold predictions are z-scored, then weights in {0,.1,…,1} are compared by training-label Pearson correlation. The selected Ridge weights are **.2 V** and **.7 A**; LightGBM gets .8 V and .3 A.

Pearson is the historical training-only selection criterion. Comparative evaluation in the handover uses CCC against the prescribed rescaled mock. The original row-wise CV does not keep repeated annotation texts together; it should not be presented as a fully group-independent performance estimate.

Both final models refit on all 622 labels. Their full-test predictions are standardized separately, blended, then affinely mapped to the supplied working moments. The original final `known()` helper uses sample SD (`ddof=1`) plus 1e-12. This yields population SDs approximately 0.080999891 V and 0.078999894 A, a negligible difference from the intended moments. The replay preserves this detail instead of silently altering the submitted file. No clipping was actually needed.

The result is mock CCC **0.7374 V / 0.8561 A** after common mock moment matching and leaderboard **0.63 / 0.59**. The paper must not convert the proxy numbers into hidden-test performance. Its best A method eventually came from Ashot instead.

## Reproduction evidence and source map

`src/train_manual_head.py --redo-cv` recovered the exact logged weights and Ridge penalties from the packaged annotation/pool matrices. `src/predict_manual_head.py` then reproduced all archived TEST outputs with maximum numerical differences on the order of 1e-15 in the tested environment. `src/replay_predictions.py` independently reconstructs the outputs from the saved standardized components.

Key original sources are `archive/team/work/train_v2.py`, `v2.py`, `family.py`, `lexfeat.py`, `induce_lexicon.py`, `ssl/box/train_tok.py`, `ssl/box/extract_tok.py`, `ssl/build_full.py`, `ssl/predict_manual.py` and `ssl/logs_predict_manual.txt`. The long `RESULTS.md` and `RESULTS_SSL.md` are chronological notebooks in prose, containing superseded protocols; they support the history, while this chapter identifies the actual final route.
