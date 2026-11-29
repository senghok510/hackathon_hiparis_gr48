# Hi! PARIS Hi!ckathon 2026 — Scientific and Technical Handover

**Research status: November 29, 2026.** Scope: notebooks 02–14, archived results and additional analyses from scientific journal V7 (mainly Sections 6, 7 and 9). This README is intended for a team member or an LLM tasked with understanding, auditing, reproducing and extending the experiments. It does not replace the executed notebooks or their detailed outputs. File names are provided for identification; adapt all paths to your own project layout.

## 1. Executive summary

We aim to predict the **valence** (positivity/negativity) and **arousal** (emotional activation) of parliamentary speeches, without official training labels. The official evaluation uses Lin's concordance correlation coefficient (CCC). We use the supplied features, reconstructed text representations and linguistic pseudo-labels (Teachers), which models learn to reproduce (Students). proxy annotations are an imperfect exploratory reference, not the true targets.

Three important levers have emerged:

1. **Signal quality:** multi-view Students often outperform their Teachers; their errors complement those of the historical Two Feature model.
2. **Location and dispersion:** CCC penalizes differences in mean or standard deviation, even when the ranking is good.
3. **Shape of the score–target relationship:** a nonlinear monotonic transformation can improve Pearson and CCC without changing the ranking of speeches. Tanh substantially improves arousal in the local experiments.

### Reference scores

| Model | CCC V on proxy | CCC A on proxy | Calibration |
|---|---:|---:|---|
| Historical Two Feature, harmonized moments | 0.59625 | 0.73081 | 3,728 local rows |
| Selected multi-view experts (04) | 0.53448 | 0.77301 | Local |
| Recalibrated Two Feature (08) | 0.59619 | 0.73055 | Full TEST |
| Experts only (08) | 0.53438 | 0.77279 | Full TEST |
| Ensemble (08) | **0.61122** | 0.78066 | Full TEST |
| Experts only + tanh | — | 0.79881 | Full TEST |
| Ensemble + tanh after A fusion | **0.61122** | **0.80779** | Full TEST |

The V and A expert columns represent different architectures: eight experts for V, seven for A. The last result was recomputed from the full predictions of 08, as documented in journal V7; it is neither an official submission nor a native output of 12. The best **reported historical official scores** for Two Feature are V=0.54 and A=0.60 (corresponding file). No new official scores for the 08/tanh ensembles are established in these documents. Do not confuse local CCC with leaderboard scores.

## 2. Data, features and evaluation

| Resource | Size / contents | Role |
|---|---|---|
| `x_train_final.csv` | 869,896 speeches | Unlabeled training corpus |
| `x_test_final.csv` | 372,812 speeches | Corpus to predict |
| `x_Italia.csv` | 438,394 speeches | Earlier EDA and feature validation; not used to fit 02–14 |
| `y_test_1pct_mock.csv` | 3,728 rows | Original local pseudo-annotations |
| `y_test_1pct_mock_rescaled.csv` | Same IDs and ranks | Reference used in 02–14 |
| `y_test_zero.csv` | Submission template | Verify schema and IDs before submitting |
| `Features_dictionary_EN_FR.xlsx` | 342 definitions | Official dictionary |

TRAIN and TEST contain `id`, `clean_text`, `date`, `source` and 214 supplied features. The targets are `valence_chunks_weighted_mean` and `arousal_chunks_weighted_mean`. Their names suggest chunk-level aggregation, but the scoring model, segmentation and exact weighting remain unknown.

| Family | Count | Nature | Directly available? |
|---|---:|---|---|
| A | 29 | Surface: lengths, punctuation, diversity | Yes |
| B | 32 | NRC VAD lexicon and coverage | Yes |
| D | 50 | Mean GloVe 50D vector | Yes |
| E | 64 | Word TF-IDF + SVD | No, reconstructed |
| F | 37 | Native-language rhetoric | Yes |
| G | 38 | English-language rhetoric | Yes |
| H | 28 | Emotional context, negation, sequences | Yes |
| I | 64 | Character TF-IDF + SVD | No, reconstructed |
| Total | 342 | 214 official + 128 alternative features | |

There is no family C. The earlier English E/I representations and the native-language E/I representations of 02–14 are different spaces: never substitute a coordinate from one for another merely because it has the same name. English GloVe reconstruction and the validation of 27/29 A features are documented in the historical sections of the journal; these are not evidence of emotional prediction accuracy. NRC describes word associations and does not provide contextual emotional ground truth.

### proxy and data splits

- Bernoulli TRAIN sample with a budget of 60,000, seed 42: 59,644 actual speeches, 45,984 `fit` and 13,660 `ref` (approximately 77/23), split by normalized-text hash (`casefold`, collapsed whitespace). `fit` is used to fit representations and models; `ref` is used in particular to measure Teacher reconstruction and standardize scores.
- proxy: 3,728 observations, 3,446 normalized-text groups. Distribution: National Assembly 990, Senate 951, US Congress 934, House of Commons 853. Three proxy observations have normalized text present in the full TRAIN; 02 includes a check excluding these rows. No exhaustive audit of near-duplicates, speakers or sessions has been conducted.
- Rescaled proxy is a positive affine transformation of the original proxy: same texts, no new labels, population mean V≈0.4847/A≈0.5181, standard deviation V≈0.0811/A≈0.0788. Its proximity to the working moments explains why CCC and Pearson are almost equal after local calibration.
- proxy Y values are not used to fit the **new** Students, Teachers or transformations; IDs are used to isolate X. Predictions are frozen before evaluation. Methodological exceptions: historical Two Feature was fitted on earlier proxy pseudo-labels; 13 reads Y to analyze errors, and successive research decisions are influenced by local scores. Do not call this independent validation.

### Metrics and calibration convention

For a target Y and prediction P:

```text
CCC = 2 * Pearson(Y,P) * sd(Y) * sd(P)
      / (var(Y) + var(P) + (mean(Y)-mean(P))**2)
```

Population standard deviation (`ddof=0`). CCC equals Pearson when the mean and variance of P match those of Y. Pearson measures linear association, Spearman rank association (average ranks for ties), and MAE mean absolute error. A positive affine transformation preserves Pearson and Spearman; a strictly monotonic nonlinear transformation can preserve ranks while changing Pearson. Clipping can change all three metrics and the moments.

Working moments (estimates reported by the team from leaderboard observations, **not officially confirmed**; do not use them in competition unless permitted by the rules):

| Target | Mean | Standard deviation | Variance |
|---|---:|---:|---:|
| V | 0.485 | 0.081 | 0.006561 |
| A | 0.518 | 0.079 | 0.006241 |

`C_t(S) = mu_t + sd_t * (S - mean(S)) / sd(S)`.

**Do not mix calibration scopes:**

- **02:** `raw`, `cal`, `clip_final`. `cal` standardizes using score moments on `ref`, then applies the target moments. The distribution of proxy predictions therefore does not match these moments exactly.
- **03–07, 09–12, 14:** `raw`, `cal_local`, `clip_final`. Calibration on the 3,728 local scores without using their Y values. Raw predictions are retained. Tables below generally report `cal_local` before clipping.
- **08 and tanh recomputation:** calibration on all 372,812 predictions, then a proxy join by ID, **without** recalibrating the subsample. This scope is more relevant to testing a future submission, but still uses proxy for evaluation.

## 3. Starting point: Two Feature and W1

Read `TWO_FEATURE_APPROACH.md` for the historical description. Two Feature combines two **final variables** per target (the Student and SVD themselves use richer representations).

- A: `native_exclamation_sentence_fraction` (+), historical `tfidf_svd_02` (−, positive pole interpreted as procedural speech, negative pole as argumentative speech).
- V: `stu_V` (TF-IDF Student trained on a lexical composite), `native_titlecase_word_fraction`. Supplied-column alternative: `nrc_V_q10` and `native_negations_density`.
- Historical method: Gaussian quantile transformation, exhaustive pair search on half the proxy rows and checking on the other half, OLS regression with intercept on approximately 15,000 proxy pseudo-labels, rescaling to label mean/SD and clipping to [0,1]. The documentation is insufficient to reproduce the weights, transformers, historical axis and Student; exact overlap with the current 3,728 annotations has not been established.

| Reported historical submission | Official CCC V | Official CCC A |
|---|---:|---:|
| Initial Two Feature | 0.43 | 0.23 |
| Means 0.45, SD 0.07 | 0.49 | 0.44 |
| Means 0.57, SD 0.07 | 0.33 | 0.50 |
| Means 0.50, SD V 0.078/A 0.070 | 0.54 | 0.60 |

The file subsequently used as the baseline is `two_feature_rescaled_v0.54_v0.60.csv`. Positive affine rescaling cannot restore distinctions lost through initial clipping. W1, another NRC/GloVe denoising approach, achieved reported official scores of 0.36/0.15; it is not our reference model. See `method_note.pdf` and journal §7.6 for the noise model and its limitations (coverage, within-speech variance, assumptions about errors).

## 4. Notebook 02 — Multi-view benchmark

**File:** `02_benchmark_emotions_multivue.ipynb` (the supplied executed version had suffix `(2)`).

### Representations and Teachers

E: word unigram/bigram TF-IDF, maximum 30,000 terms. I: character 3–5-gram TF-IDF, maximum 50,000 terms. `min_df=2`, sublinear TF, 64 SVD axes each, 5 iterations, seed 42, fitted on fit; native-language `clean_text`. Explained variance: E 18.8993%, I 22.2607%. These figures do not measure emotional quality.

The 31 signed anchors (15 V, 16 A) are fixed by linguistic interpretation rather than optimized on proxy. Exact inventory:

| Target / family | Anchors and signs |
|---|---|
| V / B | + `nrc_V_mean`, + `nrc_V_q10`, + `nrc_V_fraction_above_060`, − `nrc_V_fraction_below_040` |
| V / F | + `native_positive_frame_density`, − `native_negative_frame_density` |
| V / G | + `en_positive_frame_density`, − `en_negative_frame_density`, + `en_thanks_density`, + `en_cooperation_density`, − `en_confrontation_density` |
| V / H | + `ctx_extreme_positive_fraction`, − `ctx_extreme_negative_fraction`, + `ctx_positive_high_arousal_fraction`, − `ctx_negative_high_arousal_fraction` |
| A / A | + `exclamation_density`, + `question_density` |
| A / B | + `nrc_A_mean`, + `nrc_A_q90`, + `nrc_A_fraction_above_060` |
| A / F | + `native_exclamation_sentence_fraction`, + `native_end_exclamation`, + `native_interruption_cue` |
| A / G | + `en_confrontation_density`, + `en_emphasis_density`, + `en_intensifier_density`, + `en_exclamation_sentence_fraction` |
| A / H | + `ctx_high_arousal_fraction`, + `ctx_lexical_emotional_magnitude_mean`, + `ctx_arousal_abs_adjacent_change`, + `ctx_emotional_run_mean` |

For each teaching family, apply Gaussian Midrank to the anchors, standardize on fit, apply signs, average, then standardize the family composite. For B, reset to zero in standardized space if there are no NRC hits. The global Teacher is the equally weighted mean of family composites (V: B/F/G/H; A: A/B/F/G/H).

For each Student family k, train Ridge (`alpha=10`) on all its features to reproduce the Teacher **excluding family k**. D/E/I use the full Teacher since they have no anchors of their own. This avoids direct circularity, but families are not independent. Fusion: standardize each Student's outputs on ref, then average. Other variants: fusion by three mechanisms B/H, A/F/G, D/E/I; anti-procedure index using textual anchors and Ridge D/E/I; alternative pairs; HGB on D/E/I (100 iterations, maximum 15 leaves, L2=5). 96 emotional Ridge models + 3 procedural models + 2 HGB, 172 nonconstant signals in total, 517 prediction columns (ID + 3 variants per signal).

### Input transformations tested and results

| Transformation | CCC V | Pearson V | CCC A | Pearson A |
|---|---:|---:|---:|---:|
| Raw | 0.46525 | 0.4789 | 0.71464 | 0.7245 |
| Z-score | 0.47843 | 0.4914 | 0.71271 | 0.7221 |
| Uniform quantile | 0.51573 | 0.5206 | 0.74899 | 0.7602 |
| Gaussian quantile | 0.52144 | 0.5270 | 0.72571 | 0.7398 |
| Gaussian Midrank | 0.52752 | 0.5344 | 0.73534 | 0.7463 |
| Presence/intensity | 0.52024 | 0.5299 | 0.72739 | 0.7387 |

Quantile transformations alter the distribution; Midrank explicitly handles ties. Presence/intensity separates occurrence and intensity of rare markers. Fixed Ridge does not penalize columns with different scales equally: 04 controls this confounding effect by standardizing after transformation. The direct Teacher reaches V 0.4662/A 0.6003. HGB reaches 0.4873/0.6873. Removing E locally improves V to 0.5370; removing B improves A to 0.7515 (initial calibration). D is the block whose removal most reduces Midrank fusion performance in this experiment.

Marginal diagnostics: V `nrc_V_q10` r=0.4227, `nrc_V_mean` 0.3721; A `glove_mean_28` 0.5012, `exclamation_present` 0.4693, `period_density` −0.4659. Correlations are not causal. Initial fusion with Two Feature, recalibrated locally, reaches 0.61228 V (80/20) and 0.77886 A (50/50); the initial fusions used already calibrated predictions, not exactly the standardized signals of 08.

## 5. Notebooks 03–07 — Initial extensions

### 03 — `03_two_feature_deep_analysis.ipynb`

Alternative pairs (not a reproduction of the historical model), comparison of transformations and composite latent factors. V: `nrc_V_q10` and native negations (opposite sign). A: exclamations and anti-procedure (estimated by D/E/I). Directional combinations use fixed weights, not OLS fitted to proxy.

| Variant | CCC V | CCC A |
|---|---:|---:|
| Raw pair / Z-score | 0.45821 | 0.60356 |
| Uniform quantile | 0.46090 | 0.62402 |
| Gaussian quantile | 0.46858 | 0.61917 |
| Uniform Midrank | 0.46669 | 0.62404 |
| Gaussian Midrank | 0.48356 | 0.62263 |
| Presence/intensity | 0.49766 | 0.55287 |
| Two Latent Factors | — | 0.64556 |
| Factor interaction | — | 0.66506 |

Beta-binomial smoothing of exclamations: K exclamatory sentences out of N segments, Beta(alpha,beta) prior estimated on TRAIN, alpha≈0.03271, beta≈0.35285; `(K+alpha)/(N+alpha+beta)`. Weak prior (0.386 sentence equivalents); reconstructed pair 0.60364, smoothed 0.60468, smoothed + presence 0.61961 for A. Interaction `0.5*Z1 + 0.5*Z2 + 0.15*Z1*Z2` fixed by hypothesis. The factors are interesting but do not outperform Two Feature; this does not refute the historical model. The interaction/additive comparison does not hold all other parameters strictly constant.

### 04 — `04_teacher_benchmark.ipynb`

Specialized Teachers, out-of-family Students, Teacher–Student fusion, NRC smoothing, median of anchors, anti-procedure and control of regularization. Comparison (local CCC):

| Teacher | Direct V | Students V | Fusion V | Direct A | Students A | Fusion A |
|---|---:|---:|---:|---:|---:|---:|
| NRC | 0.43997 | 0.46209 | 0.49677 | 0.22838 | 0.40100 | 0.34279 |
| Rhetoric | 0.25858 | 0.33000 | 0.32992 | 0.54866 | 0.59936 | 0.59661 |
| H | 0.37932 | 0.47049 | 0.47678 | 0.19224 | 0.40674 | 0.32992 |
| Full | 0.46916 | 0.52591 | 0.52994 | 0.59989 | 0.75944 | 0.71216 |
| Without NRC | 0.38831 | 0.49541 | 0.47780 | 0.59182 | 0.71104 | 0.67891 |

Factorial ablation (do not confuse excluding anchors with excluding an expert):

| NRC in Teachers | Expert B in fusion | V | A |
|---|---|---:|---:|
| Yes | Yes | 0.52591 | 0.75944 |
| Yes | No | 0.51037 | **0.77301** |
| No | Yes | 0.49541 | 0.71104 |
| No | No | 0.47175 | 0.71373 |

B is useful for teaching A, but its expert harms this fusion; for V, expert B is useful. Effect of removing B on A: +0.01357; paired grouped bootstrap from journal V7, 95% CI [0.00800, 0.01895]. For V: −0.01554 [−0.02093, −0.01058]. Exploratory intervals.

| Controlled transformation (final column standardization) | V | A |
|---|---:|---:|
| Z-score | 0.48888 | 0.72352 |
| Uniform quantile | 0.52198 | 0.76028 |
| Gaussian quantile | 0.52708 | 0.74053 |
| Uniform Midrank | 0.52591 | 0.75944 |
| Gaussian Midrank | **0.53448** | 0.74749 |
| Presence/intensity | 0.53002 | 0.74122 |

**Architecture actually deployed in 08:** eight Gaussian Midrank experts for V; seven Uniform Midrank experts for A (full Teacher, expert B removed). Do not replace the latter with uniform quantile just because that mode performs best among eight-expert models.

Pearson A by institution, Two Feature → seven experts: National Assembly 0.78954→0.82207; Senate 0.83915→0.85431; Congress 0.70566→0.79692; Commons 0.36690→0.46476. The last remains difficult. No institution-specific recalibration. Students outperform direct Teachers in all ten comparisons in the first table; a denoising effect is plausible but not causally demonstrated.

### 05 — `05_latent_emotional_factors.ipynb`

PCA, MFA (block balancing), factor analysis (FA), ICA, regularized CCA, regularized MAXVAR GCCA, 8 components. FA/ICA on at most 15k observations. Spaces are fitted without Y; emotional orientation uses anchors. Explaining common covariance does not necessarily identify emotion.

| Method | CCC V | CCC A | Spearman A |
|---|---:|---:|---:|
| PCA | 0.45112 | 0.66310 | 0.71141 |
| MFA | 0.25170 | 0.67474 | 0.77807 |
| FA | 0.40818 | 0.65347 | 0.71960 |
| ICA | 0.23672 | 0.68391 | 0.78973 |
| Ridge CCA | 0.41605 | 0.49425 | 0.60306 |
| GCCA | 0.33874 | 0.65932 | 0.74016 |

CCC is lower than Two Feature, but ICA/MFA rank A better than Two Feature (Spearman 0.76747). This motivates 12, which improves these scores without further training. Latent methods have not been definitively ruled out. MFA is labeled AFM in the French journal.

### 06 — `06_discourse_regimes.ipynb`

Six weakly supervised categories (procedure, confrontation, gratitude, argumentation, question, interjection), balanced logistic gate on D/E/I and conditional experts. Emotional offsets fixed by hypothesis. Regimes can overlap and their anchors are not true labels.

| Variant | V | A |
|---|---:|---:|
| Global | 0.52591 | 0.75944 |
| Regimes without offsets | 0.37662 | 0.68063 |
| Regimes with offsets | 0.43084 | 0.69416 |
| 65/35 global/regime fusion | 0.51203 | 0.75201 |

No improvement. A future approach using continuous degrees of procedure/confrontation would be more flexible.

### 07 — `07_emotional_chunk_analysis.ipynb`

Document-level TF-IDF Students (20k word features, 25k character features, training on at most 12k speeches), applied to 40-word blocks or sentences. Aggregations: mean, length-weighted mean, extreme quantile (q10 V / q90 A), final segment, peak-end, softmax. **`extreme` is not the pure min/max**; peak-end does use min/max. Actual NRC/GloVe/H features are not recomputed per chunk, so there is a distribution shift between training and prediction.

| Aggregation | Blocks V | Blocks A | Sentences V | Sentences A |
|---|---:|---:|---:|---:|
| Mean | 0.40015 | 0.66214 | 0.39880 | 0.64192 |
| Weighted | 0.40486 | 0.66445 | 0.39964 | 0.64712 |
| Extreme quantile | 0.40117 | 0.67859 | 0.38326 | 0.55670 |
| Last | 0.34093 | 0.63581 | 0.33280 | 0.48769 |
| Peak-end | 0.38672 | 0.66841 | 0.39917 | 0.53492 |
| Softmax | 0.40196 | 0.66377 | 0.40196 | 0.61464 |
| 70% document / 30% chunk fusion | 0.51102 | 0.74937 | 0.51196 | 0.74612 |

Fusions remain below the global document-level expert. These trials do not reproduce the official chunk pipeline.

## 6. Notebooks 08–14 — Deployment and further investigation

### 08 — `08_full_test_submission.ipynb`

Reconstruction of the native-language vectorizers/SVD of 02 from the cached texts and splits. Compare against archived E/I coordinates, then against 04 scores; stop by default if incompatible (do not enable `ALLOW_REBUILT_BASIS` and claim exact reproduction). Project the full TEST in batches of 5,000; save models in `models_08.joblib`. No vectorizer, transformer or Ridge fitting on TEST.

| Reproduction check | V | A |
|---|---:|---:|
| Pearson against predictions of 04 | 0.9999999989 | 0.9999999995 |
| Maximum difference after local calibration | 0.0000412 | 0.0000317 |

`ei_rebuilt_mismatch=false`. Maximum E/I differences below 0.00018 on the compared splits. The reproduction concerns the alternative basis, not the official representations.

Fusion after standardizing signals over the entire TEST: V = 80% Two Feature + 20% eight experts; A = 50% Two Feature + 50% seven experts. Final calibration on TEST, then join to proxy, without local recalibration. Each of the three candidate CSVs contains 372,812 unique IDs, no missing values, matching moments and no need for final clipping.

| Model | CCC V | Pearson V | MAE V | CCC A | Pearson A | MAE A |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0.59619 | 0.59625 | 0.05613 | 0.73055 | 0.73081 | 0.04467 |
| Experts | 0.53438 | 0.53448 | 0.06317 | 0.77279 | 0.77301 | 0.04231 |
| Ensemble | 0.61122 | 0.61126 | 0.05556 | 0.78066 | 0.78092 | 0.04104 |

Grouped bootstrap (journal V7, 1,000 draws): ensemble vs baseline gain V +0.01503 [0.01103, 0.02144]; A +0.05010 [0.04019, 0.05947]. This does not quantify official generalization or adaptive selection.

Essential files: `full_raw.csv`, `baseline_candidate.csv`, `experts_candidate.csv`, `ensemble_candidate.csv`, `full_distributions.csv`, `full_local_metrics.csv`, `full_manifest.json`, `ei_reproduction.csv`, `local_reproduction.csv`, `models_08.joblib`. `EXPORT_SUBMISSION=False` in the supplied run; candidate files, not evidence of submission.

### 09 — `09_teacher_student_matrix.ipynb`

Instead of a composite Teacher, fit a Ridge model for each directed pair Teacher from family j → Student from another family k. 28 V pairs (4 × 7), 35 A pairs (5 × 7), 63 in total. Gaussian Midrank inputs for V / uniform quantile for A. Two measures with distinct objectives: Teacher reproduction R² on unlabeled `ref` and Pearson with proxy Y. Also compare fusions by Teacher and across all pairs.

proxy Pearson matrices (rounded; rows = Teachers, columns = Students; diagonal intentionally excluded):

**Valence**

| Teacher / Student | A | B | D | E | F | G | H | I |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B | .335 | — | .408 | .300 | .323 | .391 | .393 | .338 |
| F | .210 | .379 | .382 | .146 | — | .186 | .324 | .178 |
| G | .009 | .260 | .340 | .148 | .143 | — | .234 | .184 |
| H | .332 | .428 | .425 | .316 | .339 | .388 | — | .328 |
**Arousal**

| Teacher / Student | A | B | D | E | F | G | H | I |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | — | .216 | .490 | .393 | .438 | .435 | .194 | .402 |
| B | .299 | — | .308 | .380 | .335 | .337 | .172 | .377 |
| F | .454 | .141 | .390 | .304 | — | .445 | .092 | .346 |
| G | .692 | .550 | .656 | .577 | .705 | — | .328 | .617 |
| H | .322 | .214 | .358 | .377 | .352 | .291 | — | .374 |

| Teacher | Direct V | Student fusion V | Direct A | Student fusion A |
|---|---:|---:|---:|---:|
| A | — | — | 0.42790 | 0.47099 |
| B | 0.43997 | 0.46764 | 0.22838 | 0.40251 |
| F | 0.18378 | 0.40846 | 0.41062 | 0.37924 |
| G | 0.26533 | 0.26686 | 0.46111 | **0.75271** |
| H | 0.37932 | 0.47489 | 0.19224 | 0.40747 |
| All pairs | — | 0.53261 | — | 0.77195 |

Discovery: G (English confrontation, emphasis, intensifiers, exclamations) is the best isolated A Teacher in this benchmark. For V, B/H to D/B/H are promising. The association between ref R² and proxy Pearson across pairs is 0.22314 V and **0.00505 A**. A examples: A→F, R² 0.949 but Pearson 0.438; G→F, R² 0.297 and Pearson 0.705; G→D, R² 0.132 and Pearson 0.656. Fidelity to the pseudo-label is not the same as emotional prediction quality. Hypothesis: projections filter out nuisance components; alternative: shared style/source factors. No causal evidence; pairs are dependent.

Read `teacher_student_matrix.csv`, `teacher_student_ref.csv` and the four heatmaps. Decomposing the four G anchors individually into 28 new pairs **has not yet been executed**.

### 10 — `10_probabilistic_teacher.ipynb`

Attempt to estimate the relative reliability of family composites using one-factor analysis on TRAIN: oriented loadings, positive weights accounting for uniquenesses, regularization delta=0.1 or 0.5; covariance-based control to limit redundancy. For a Student, remaining weights are renormalized outside its family, but the global factor is not refitted; indirect dependence remains.

| Variant | CCC V | CCC A |
|---|---:|---:|
| Equal-weight Teacher | 0.46916 | 0.59989 |
| Redundancy-adjusted Teacher | 0.46147 | 0.59332 |
| Factor delta 0.1 | 0.44554 | 0.47762 |
| Students delta 0.1 | 0.49964 | 0.47966 |
| Fusion delta 0.1 | 0.50623 | 0.49798 |
| Factor delta 0.5 | 0.45515 | 0.49515 |
| Students delta 0.5 | 0.50333 | 0.50081 |
| Fusion delta 0.5 | 0.51198 | 0.51681 |
| Conventional experts (control) | 0.53448 | 0.76028 |

A weights delta 0.1: A=.2307, B=0, F=.6670, G=.1023, H=0. V weights: B=.3732, F=.0267, G=.0315, H=.5685. The common factor eliminates B and underweights G for A, contrary to observations from 04/09. Negative result for this one-factor hypothesis, not for all probabilistic weak supervision. Read `factor_weights.csv`.

### 11 — `11_valence_semantic_modeling.ipynb`

V only: hypothesis that 64-axis SVD loses rare emotional expressions. Native-language TF-IDF **without SVD**, 40,000 fit speeches; word unigrams/bigrams and character 3–5-grams, 60,000 dimensions each, `min_df=2`, sublinear TF, float32. Sparse matrices, respectively 3,300,884 and 34,308,814 nonzero entries. Ridge alpha=10, `lsqr` solver. NRC, NRC+H, stance F/G and full Teachers; n-gram coefficients and word/character fusions.

| Teacher | Words | Characters | Fusion |
|---|---:|---:|---:|
| NRC | 0.43520 | 0.45779 | 0.45279 |
| NRC + H | 0.45305 | 0.47609 | 0.47163 |
| Stance F/G | Not displayed | 0.31196 | 0.30964 |
| Full | 0.49958 | **0.51937** | 0.51830 |

NRC + Title Case variant 0.46702. Controls: eight experts 0.53448, Two Feature 0.59625. Characters outperform words in the three displayed comparisons; H improves NRC; higher dimensionality alone is insufficient. Actual `stu_V` remains unreproduced. Fusion of `char_complet` with Two Feature has not been checked. Figures come from the executed notebook outputs; complete CSVs were not in the archives received at the time of this review. Include them if available.

### 12 — `12_output_transformations.ipynb`

Post-process existing Two Feature and 04/05 scores without retraining. For a score S, Z = zscore(S), transformations: identity, uniform average rank `(rank(S)-0.5)/n`, Gaussian Midrank (inverse normal CDF), tanh(Z), arcsinh(Z), logistic, Yeo–Johnson (parameter estimated on scores, not Y). Then common affine calibration.

| Transformation | CCC A seven experts | Pearson A | Spearman A | MAE A | CCC V Two Feature |
|---|---:|---:|---:|---:|---:|
| Identity | 0.773010 | 0.773013 | 0.811411 | 0.042195 | **0.596249** |
| Uniform Midrank | 0.798166 | 0.798169 | 0.811411 | 0.038951 | 0.579142 |
| Gaussian Midrank | 0.771448 | 0.771451 | 0.811411 | 0.041870 | 0.594656 |
| Tanh | **0.799530** | 0.799533 | 0.811411 | 0.038287 | 0.569836 |
| Arcsinh | 0.790094 | 0.790098 | 0.811411 | 0.040082 | 0.590465 |
| Logistic | 0.788965 | 0.788968 | 0.811411 | 0.040309 | 0.591470 |
| Yeo–Johnson | 0.774300 | 0.774303 | 0.811411 | 0.042382 | 0.595565 |

Tanh progressively compresses extremes and improves Pearson/CCC A without changing Spearman. Final standardization restores the mean and variance: this is not simply a reduction in variance. No gain on Two Feature V; identity retained. ICA A 0.68391→0.77359 and MFA A 0.67474→0.76096 after uniform Midrank; their good rankings are better exploited. These results are calibrated locally, not on full TEST. The CSVs of 12 were not in the archives received at the time of this review; include them if available.

### 13 — `13_residual_text_analysis.ipynb`

Supervised diagnostic (no model fitting). Compare absolute errors of locally recalibrated Two Feature and experts. Descriptive threshold 0.05. Sample deduplicated texts, up to 50 per group/target (400 maximum) for qualitative review.

| Group | V | A |
|---|---:|---:|
| Both close | 1114 | 1782 |
| Only Two Feature close | 860 | 591 |
| Only experts close | 622 | 663 |
| Both far away | 1132 | 692 |

Difference D = Two Feature absolute error − experts' absolute error. A correlations: `nrc_hit_count_log` +0.21941, `nrc_A_max` +0.20892, `ctx_valence_std_high_arousal` +0.20479, `log_n_words` +0.19553, `type_token_ratio` −0.20449, `en_polite_address_density` −0.20334. Experts appear relatively better on long texts; Two Feature on some formal interventions. Potential confounders: length, source, style, annotations. Examples (original wording retained): “Avec vous, on ne comprend plus rien” (proxy A 0.649, TF 0.472, experts 0.597; roughly, “With you, nothing makes sense anymore”); “Mr. Speaker, will the gentleman yield?” (0.440, 0.438, 0.563). An administrative question is not necessarily highly activated.

Read `error_groups.csv`, `residuals_all.csv`, `residual_features.csv`, `texts_review.csv`. No `metrics.csv` expected. Errors must not be used to fit a fusion gate if we wish to preserve the protocol without training on proxy.

### 14 — `14_two_feature_reverse_analysis.ipynb`

Ridge reconstruction of available historical features from other families, R² on ref; emotional correlation of original features, reconstructed features and residuals on proxy. Actual historical E coordinates and `stu_V` are missing; SVD 02 used here is the native-language proxy.

| Feature (target) | Excluded family | R² ref | Original Pearson | Reconstructed | Residual |
|---|---|---:|---:|---:|---:|
| Exclamation fraction (A) | F | 0.97382 | 0.43211 | 0.42651 | 0.02865 |
| Title Case (V) | F | 0.84493 | 0.22961 | 0.23758 | −0.00043 |
| Alternative SVD 02 (A) | E | 0.96806 | 0.24156 | 0.24573 | 0.00996 |

I alone reconstructs alternative SVD 02 with R² 0.96212. Strong redundancy, but a marginally uncorrelated residual may contain conditional/nonlinear information. Read `feature_relationships.csv`, `reconstruction_ref.csv`. Provide the actual `stu_V` and historical SVD covering the cache IDs to extend this analysis.

## 7. Latest recomputation: tanh on full TEST (outside the notebooks)

After receiving 11/12, the transformations were recomputed on `full_raw.csv` from notebook 08, joining the 3,728 proxy Y values by ID after global calibration. No further training. Journal V7 §9.12.

| A model | CCC | Pearson | Spearman | MAE |
|---|---:|---:|---:|---:|
| Two Feature | 0.73055 | 0.73081 | 0.76747 | 0.04467 |
| Seven experts | 0.77279 | 0.77301 | 0.81141 | 0.04231 |
| 50/50 ensemble | 0.78066 | 0.78092 | 0.82419 | 0.04104 |
| Experts + uniform rank | 0.79752 | 0.79779 | 0.81141 | 0.03905 |
| Experts + tanh | 0.79881 | 0.79908 | 0.81141 | 0.03840 |
| Fusion after transforming experts | 0.79926 | 0.79955 | 0.82666 | 0.03855 |
| Tanh after fusion | **0.80779** | **0.80811** | 0.82419 | **0.03706** |

| A distribution (372,812 rows) | Ensemble | Ensemble + tanh |
|---|---:|---:|
| Mean | 0.518 | 0.518 |
| SD | 0.079 | 0.079 |
| Variance | 0.006241 | 0.006241 |
| Min | 0.350946 | 0.399312 |
| Max | 0.775403 | 0.648311 |
| Skewness | 0.386607 | 0.161495 |
| Excess kurtosis | −0.346302 | −1.288820 |

Paired bootstrap by text group (1,000 draws, seed 42, 3,446 groups; fixed predictions, no recalibration on draws): tanh after fusion vs ensemble +0.02713 [0.01713, 0.04039]; vs Two Feature +0.07723 [0.06805, 0.08651]; experts+tanh vs experts +0.02603 [0.01696, 0.03808]. Exploratory CIs, not corrected for multiplicity or selection.

### Reproducing the latest result without rerunning models

Set the two input paths to the corresponding files in your own environment. This is a **reproduction diagnostic**, not an official export. The `baseline_V/A` and `experts_V/A` columns are in the same CSV and therefore aligned by construction; other columns are retained for auditing. The code uses the historical working moments only if their use is permitted in the relevant context.

```python
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# Replace these paths with the actual locations of your files.
RAW_PATH = Path('full_raw.csv')
proxy_PATH = Path('y_test_1pct_mock_rescaled.csv')
raw = pd.read_csv(RAW_PATH)
assert len(raw) == 372_812 and raw.id.notna().all() and raw.id.is_unique

def zscore(x):
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all() or x.std(ddof=0) < 1e-12:
        raise ValueError('Invalid or constant signal')
    return (x - x.mean()) / x.std(ddof=0)

v = 0.8*zscore(raw.baseline_V) + 0.2*zscore(raw.experts_V)
a = 0.5*zscore(raw.baseline_A) + 0.5*zscore(raw.experts_A)
p = pd.DataFrame({'id': raw.id,
                  'V_pred': 0.485 + 0.081*zscore(v),
                  'A_pred': 0.518 + 0.079*zscore(np.tanh(zscore(a)))})
for col, mu, sd in [('V_pred', .485, .081), ('A_pred', .518, .079)]:
    x = p[col].to_numpy()
    assert np.isclose(x.mean(), mu) and np.isclose(x.std(ddof=0), sd)
    assert ((x >= 0) & (x <= 1)).all()  # no clipping required here

# Evaluate only after constructing predictions.
y = pd.read_csv(proxy_PATH)
print('Y columns:', y.columns.tolist())
# Adapt only the Y column names if the local export differs.
cols = {'V': 'valence_chunks_weighted_mean', 'A': 'arousal_chunks_weighted_mean'}
assert set(cols.values()).issubset(y.columns), 'Check Y schema'
assert len(y) == 3728 and y.id.is_unique
m = y.merge(p, on='id', how='left', validate='one_to_one')
assert m[['V_pred', 'A_pred']].notna().all().all()
for t, target in cols.items():
    yy = m[target].to_numpy(dtype=float)
    pp = m[t + '_pred'].to_numpy(dtype=float)
    assert np.isfinite(yy).all()
    r = np.corrcoef(yy, pp)[0, 1]
    ccc = 2*r*yy.std()*pp.std()/(yy.var()+pp.var()+(yy.mean()-pp.mean())**2)
    print(t, 'CCC=', ccc, 'Pearson=', r,
          'Spearman=', spearmanr(yy, pp).statistic,
          'MAE=', np.mean(np.abs(yy-pp)))
# Expected CCC: approximately V 0.61122 and A 0.80779.
# Do not refit mu/sd on m; no automatic submission.
```

The tanh parameter is 1 (`tanh(z)`). Testing a family `tanh(lambda*z)` is future work, not an optimization already performed. Avoid selecting lambda on proxy and then presenting the same result as independent validation. The true marginal distribution of Y is unknown; matching its first two moments determines neither its quantiles nor the optimal conditional relationship.

## 8. Technical handover and reproducibility

The recipient needs the shared Python modules, not just the notebooks: several cells import external functions. Retain executed versions (with their outputs) and, if modified, preserve a separate original. `common.py` and `schema.py` are shared across both code packs; `experiments.py` comes from 03–07 and `research_next.py` from 08–14. Ensure that the modules are importable in the recipient's Python environment, irrespective of file organization. Do not confuse the code-pack READMEs with this document.

The raw CSVs represent several GB, and the cache may be large. If the teammate already has the data, there is no need to duplicate them; however, the same source file versions and row order are necessary. The cache comprises `train_sample.parquet`, `test_proxy.parquet` and `masks.npz`. Provide the cache or the means to reconstruct it. `models_08.joblib` is approximately 130 MB uncompressed; it can be omitted from a lightweight archive if 08 can be rerun. Only load joblib objects from trusted sources. Share texts, pseudo-annotations and data only with persons or services authorized by the competition and data-sharing rules.

### Installation and execution

In the Jupyter environment being used (match versions as closely as possible; scikit-learn 1.8.0 was recorded for 02):

```bash
python -m pip install numpy pandas scipy scikit-learn matplotlib pyarrow joblib threadpoolctl ipykernel nbformat
python -m pip freeze > requirements_execution.txt
```

1. Check the first cell of each notebook and the path definitions in the shared modules. Adapt `ROOT`, the input/output paths, cache location and Python module search path to the actual environment. The original automatic root detection is not guaranteed to work with a different layout.
2. **Important for 02:** the originally executed version may not find the historical baseline automatically. Set `BASELINE` to the actual path of `two_feature_rescaled_v0.54_v0.60.csv` and check `BASELINE.exists()`. Verify the baseline location in subsequent notebooks as well.
3. If the cache does not exist, run 02, including the Parquet/masks saving cell. Alternatively, after adapting the paths in the shared module, execute `common.py` with the `--prepare` flag once. Compare counts, IDs, splits, projections and results with the archived versions. Do not rebuild the cache while other notebooks are running. If the cache is partial, move it aside before rebuilding; do not mix E/I bases.
4. Run 03–07, then 08–14. More specifically, 03 can reuse `predictions_frozen.csv` from 02 for its fusions; 08 audits predictions from 04; 12 uses results from 04 and 05; 13 uses 04. The other notebooks mainly depend on the common cache and baseline.
5. By default, 03–14 use 2 numerical threads and 200 bootstrap draws; boosting in 04 is disabled. 02 uses 4 threads and HGB is enabled. 08 and 11 can use substantial RAM (SVD/character TF-IDF). Kernels do not share cache memory; run in several waves if necessary. 12/13 are fast but also load data. If the first cell appears stuck, instrument the imports and `Bench(...)`, check RAM and paths rather than rebuilding the cache.
6. Back up historical results before running all cells again: scripts may overwrite them. Archive the executed notebook, configuration, versions and results together.

The 02 cache is a legacy cache without a comprehensive manifest of feature values. `ALLOW_LEGACY_CACHE=True` accepts this cache with a warning; matching ID/split hashes does not prove that all values are identical. The reconstruction in 08 is an additional check. Any new variant must be identified as such, not presented as an exact reproduction.

### Result files and source archives

| Typical file | Purpose |
|---|---|
| `metrics.csv` | Metrics by model, target, variant and scope; do not select only the highest-scoring row |
| `predictions_frozen.csv` | Predictions by ID, raw/calibrated/clipped versions |
| `model_registry.csv` | Definition and provenance of signals |
| `prediction_distributions.csv` | Moments, range, clipping |
| `config.json` | Parameters, counts and SHA-256 hashes, depending on the notebook |
| `subgroups.csv` | Institutions, length, coverage and checks |
| `bootstrap_V.csv`, `bootstrap_A.csv` | Exploratory uncertainty; 02 uses `bootstrap.csv` |
| `evaluation_groups.csv`, `feature_diagnostics.csv` (02) | Text groups, feature diagnostics |
| PNG figures | Visualization; CSVs remain the numerical reference |

Inventory of source archives actually examined for the original README (historical provenance, not a required packaging layout):

| Source received | Contents |
|---|---|
| `02_benchmark_emotions_multivue(2).ipynb` + separate CSVs | Executed notebook 02 and its results |
| `notebooks_recherche_03_07.zip` | Code 03–07 and common/experiments modules |
| `nouveaux_résultats.zip` | Five executed notebooks 03–07 |
| `résultats.zip` | Results 03–07 |
| `notebooks_recherche_08_14.zip` | Code 08–14 and common/research_next modules |
| `noteboooks nouveau.zip` | Notebooks 08–14 and modules; versions 11/12 then had no outputs |
| `nouveau.zip` | Results 08,09,10,13,14, including joblib and full CSVs from 08 |
| `11_valence_semantic_modeling.ipynb`, `12_output_transformations.ipynb` | Latest executed versions, preferable to versions without outputs |
| `journal_eda_v7.tex` / `.pdf` | Full reference journal, especially §7 and §9 |

The 11/12 result CSVs were not present in the archives examined, although their executed notebooks display metrics. Include those files from the working environment if available, or regenerate them. Full-TEST tanh transformations and their additional bootstraps are documented in the journal; the code above reproduces the best result, which is not already contained in `ensemble_candidate.csv` from 08. Journal V7 also contains more detailed tables and results computed outside the notebooks; bootstrap interval values may differ slightly from earlier messages (protocol/draws). The results of 08 are complete; large TRAIN/TEST files and the actual cache were not in the archives received for this review.

## 9. Limitations, audit and roadmap

### What is established / what is not

| Experimental observation | Reasonable interpretation | Limitation |
|---|---|---|
| 04: Students > Teachers | Multi-view projection is useful | Causal denoising not demonstrated |
| 04: B useful as Teacher but not as A expert | Asymmetric roles | Result specific to these anchors, fusion and proxy |
| 09: G is the best isolated A Teacher | Investigate confrontation/intensification | Individual contributions of the four anchors not identified |
| 09: ref R² and proxy Pearson weakly associated | Teacher fidelity ≠ emotional relevance | Pairs are not independent |
| 10: probabilistic factor reduces A performance | Common factor poorly aligned with emotion | Does not refute all measurement models |
| 11: high dimensionality alone insufficient | Teacher quality may be limiting | Actual historical method unknown |
| 12: tanh preserves ranks and increases CCC A | Score–target shape matters | Selection on proxy; official target shape unknown |
| 13/14: complementary errors and redundancy | Investigate mechanisms and conditional fusion | No causal evidence, proxy SVD only |
| 08: full reproduction and matching moments | Technically deployable pipeline | No evidence of official score |

### Priority risks to audit

- **Competition rules:** independently check whether external resources, pseudo-annotations, TEST data usage and moments estimated from the leaderboard are permitted. If not, exclude these elements from all submitted models. No instruction to probe the leaderboard to recover labels.
- **Data leakage / overfitting:** verify provenance of the historical 15k proxy labels and overlap with the 3,728 current proxy rows; new models do not use Y for fitting, but architectures, weights and transformations have been selected adaptively using proxy results. Local and full-set mean/SD calibration are transductive transformations of X-derived scores; do not automatically equate this with inductive validation. No independent official test.
- **Splits:** check unique IDs, joins by ID and order, normalized-text groups, near-duplicates, dependencies by speaker/session, and cache consistency. Fit vectorizers, feature transformers and models only on fit. Check specific branches where output transformations use TEST scores.
- **Metric:** CCC with population moments, correct columns and variants. Do not compare CCC values with different calibration scopes without Pearson or explicit harmonization. Do not recalibrate by subgroup. Do not confuse ranks, marginal distributions and conditional errors.
- **Reproducibility:** library versions, randomness, observation order and SVD signs. SHA-256 hashes relate to specific files or IDs, not all raw data. Exact reproduction of Two Feature remains blocked by missing original artifacts.
- **Uncertainty:** paired text-group bootstrap on fixed predictions, not a leaderboard interval or a correction for multiple searches. Earlier partial LLM annotations are a potential additional source (selection bias and duplicates), not ground truth.

### Proposed experiments not yet executed

1. Independent validation and rule verification; validate the final ensemble without multiplying adaptive choices on proxy.
2. Decompose G into 4 individual Teachers (confrontation, emphasis, intensification, exclamations) × 7 Students; compare and control for length/source, then study B/H mechanisms for V.
3. Recover the actual `stu_V`, historical SVD 02 and Two Feature OLS artifacts; compare before clipping.
4. Study distribution shapes (histograms, CDF, QQ, skewness, kurtosis, ties) and prespecified tanh sensitivity; do not assume proxy reflects the official distribution.
5. Fusions with transformed ICA/MFA and `char_complet`; investigate complementary information, not only individual CCC.
6. Conditional fusion based on length, coverage and procedure; investigate Commons in particular; manually analyze error texts. Fix rules and parameters without Y, or use independent validation if supervised.
7. Learning curves with larger fit sets, specialized valence/stance Teachers, actual features computed per chunk. Document the selection of new architectures before evaluation.

## 10. Instructions for the LLM conducting the audit

You are receiving notebooks, their outputs and a scientific journal related to the Hi!ckathon. Act as an independent Data Science/NLP auditor. This README is an index and summary, **not proof that every claim exactly matches the code**. Systematically verify claims against executed notebooks, shared modules and CSV/configuration files. Do not invent missing results. Do not modify historical scripts or results without explicit instruction.

Produce a table for each notebook: hypothesis tested, inputs, splits, preprocessing, pseudo-labels, models/parameters actually executed, measured results, evidence files, dependencies, limitations and any discrepancies between README/journal/code. In particular, verify the different calibration scopes of 02 and 08, the eight vs seven experts, the distinction between NRC in the Teacher and in the expert, actual historical E/I versus native-language proxies, aggregation rules of 07, sources of Y and when they are read, and reproduction of the latest tanh score from full predictions. Distinguish local results, reported official results, hypotheses and proposals. If you can execute code, start by auditing archived predictions and small CSV files without massive recomputation. Report any inconsistency and its impact. Do not recommend any action that violates the rules; if information is unknown, state that explicitly. Do not turn exploratory proxy results into evidence of independent generalization.

**Reference sources:** scientific journal `journal_eda_v7.tex` / `journal_eda_v7.pdf` (Sections 6, 7, 9), `TWO_FEATURE_APPROACH.md`, `method_note.pdf`, executed notebooks and archives listed in Section 8. Numbers are rounded for readability; use the CSVs for exact precision. Earlier journal sections are historical: they sometimes describe steps that were still pending at the time of writing and have since been completed.
