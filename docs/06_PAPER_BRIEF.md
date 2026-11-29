# Two page paper writing brief

## Suggested central account

**Working title:** Calibrated Weak and Limited Supervision for Parliamentary Affect

The scientific account is a comparison of two routes under absent official training labels. Linguistic feature teachers and out-of-family students produce the best recorded Arousal result. A small team-annotated dataset with broad engineered and self-supervised representations produces the best recorded Valence result. CCC calibration is essential, and a locally beneficial output transform fails to transfer from the validation proxy to the hidden scorer.

Use **V .63** and **A .69** as separately observed best target results. Name their separate source files. Do not imply a newly submitted joint model or invent author names, an official rank, an official overall score, or the exact hidden target generator.

## Space allocation

| Part | Approximate space | Essential content |
| --- | --- | --- |
| Title and abstract | 1/5 page | Problem, two supervision routes, calibration, final observed scores |
| Data and preprocessing | 1/4 page | 869,896/372,812 rows; four parliaments; 214 supplied + 128 reconstructed features; translation/native-view distinction |
| Methods | 2/3 page | Teacher/student equations; V annotated head; exact final weights; one CCC/calibration equation |
| Results | 1/2 page | Small table with mock and leaderboard columns; identity/tanh reversal |
| Discussion and limits | 1/5 page | Proxy mismatch, repeated-text/CV limits, labels according to team, exact translation inferred |
| References | Remaining space | GloVe, NRC v2 and CCC; add other method references if space permits |

This is a writing aid, not a rendered template with a guaranteed page count. Follow the competition's actual page/font/reference rules when typesetting. Longer implementation detail belongs in this package, not in the two-page body.

## Editable starting abstract

We study valence and arousal prediction for French and English parliamentary excerpts without official training labels. We combine supplied lexical, semantic and rhetorical summaries with reconstructed word and character TF-IDF representations. Two complementary approaches are explored: out-of-family Ridge students trained on linguistic pseudo-targets, and a Ridge/LightGBM blend fitted to 622 team annotations using engineered and self-supervised features. Predictions are calibrated to estimated target moments for Lin's concordance correlation coefficient. The annotated blend achieves the best recorded valence score of 0.63, while the feature-taught expert model achieves the best recorded arousal score of 0.69 in a separate submission. Tanh output shaping improves arousal agreement with a validation proxy but lowers the hidden-scorer result, illustrating that moment calibration does not remove proxy-target disagreement.

## Editable method text

**Data and representations.** The corpus contains 869,896 unlabeled training excerpts and 372,812 test excerpts from the French Assemblée nationale and Sénat, UK Commons and US Congress. The supplied 214 numeric features describe surface form, NRC affect, GloVe means, rhetoric and local context. Two dictionary-specified 64D TF-IDF/SVD families were missing and reconstructed. The team's representations use an English text view, including a saved French-to-English opus-mt reconstruction; Ashot's alternative word and character spaces fit native text on its own fit subset. These bases are kept distinct.

**Feature-taught experts.** Signed affect anchors are rank-normalized, averaged within evidence families and standardized using unlabeled fit data. For each input family k, a Ridge model learns the composite of anchor families excluding k. This avoids direct same-family teaching, although feature views remain correlated. Valence averages eight Gaussian-midrank experts. Arousal averages seven uniform-midrank experts, removing the NRC student while retaining NRC anchors in the other teachers. Ridge alpha is 10. Models fit 45,984 rows from a 59,644-row TRAIN sample with normalized texts grouped across the fit/reference split. The final hidden-scorer A predictor retains an identity output shape.

**Limited supervision.** The V route fits 622 annotations identified by the team as human labels. It uses 636 features: 214 supplied, 128 reconstructed SVD, 30 engineered/students/composite indicators, and 264 outputs of a scratch-trained token encoder with frozen GloVe-300 inputs. The encoder learns masked language, punctuation and lexical NRC objectives without excerpt affect annotations. Final preprocessing fits only unlabeled pool features. RidgeCV and shallow LightGBM fit the annotation labels. Shuffled 10-fold annotation-only CV selects Ridge/LightGBM weights of .2/.8 for V and .7/.3 for A. The output file does not directly blend in the label-free v3 prediction vector despite its filename.

**Calibration and evaluation.** For score s, we apply `p=mu+sigma*(s-mean(s))/sd(s)`, with working moments V .485/.081 and A .518/.079. Primary local CCC uses 3,728 rescaled mock targets and prediction moment matching on that sample; actual files calibrate on full TEST. proxy targets do not fit the two final models. Architecture selection has used the proxy repeatedly, so this local comparison is exploratory. Recorded leaderboard values provide the final observed hidden-scorer evidence.

## Suggested result table

| Method | proxy CCC V | proxy CCC A | Leaderboard V | Leaderboard A |
| --- | ---: | ---: | ---: | ---: |
| Historical calibrated two-feature | .596 | .731 | .54 | .60 |
| Annotated Ridge/LightGBM blend | .737 | .856 | **.63** | .59 |
| Feature-taught experts, identity | .534 | .773 | — | **.69** |
| Feature-taught experts, tanh A | .534 | .799 | — | .66 |

If the historical pair is included, state that its OLS weights used earlier proxy labels and that it is excluded from the final expert method. The dashes denote unavailable scores, not zeros. No exact V score was provided for the two Ashot submissions.

## Editable discussion text

Matching mean and variance substantially improved the early submissions, consistent with CCC's penalty for location and scale error. However, calibration did not make the validation proxy interchangeable with the hidden scorer. Tanh preserved ranking and the intended final moments but improved mock A CCC by approximately .026 while reducing the leaderboard score by .03. The result favors identity for this model and scorer. Feature-taught experts generalize differently from the annotation-trained blend, motivating target-specific methods. Limitations include repeated proxy-guided design choices, row-level annotation CV despite repeated texts, unknown hidden scoring labels and incomplete reconstruction of the organizers' translation process. These observations support a practical calibrated weak-supervision method, not a general claim to recover emotion from unlabeled variance alone.

## Evidence for each headline statement

| Statement | Source in the package |
| --- | --- |
| Final manual head and weights | `archive/team/work/ssl/predict_manual.py`, `ssl/logs_predict_manual.txt`, `models/manual_head/fit.json` |
| Exact 636-column order | `configs/manual_feature_columns.json` |
| Successful final-head refit | `outputs/reproduced_manual_from_features.verification.json`, `verification/manual_head_refit.log` |
| Ashot exact model structure | `archive/ashot/results/08_full_test/models_08.joblib`, `configs/ashot_anchors.json` |
| 519 local signals and negative experiments | `archive/integration/ashot_all_models_ccc.csv`, `archive/ashot/results/` |
| Latest .69/.66 results | `results/leaderboard_scores.csv`, `verification/user_clarifications.json` |
| Annotation provenance statement | `verification/user_clarifications.json`; older contrary claim is unverified |
| Translation fidelity | `archive/team/work/translation_tfidf_pipeline/README.md` and probes |
| Calibration and CCC scope | `src/metrics.py`, `docs/05_EVALUATION_AND_RESULTS.md` |

## Details to avoid compressing incorrectly

- “No official labels” does not mean the V model was wholly unsupervised: it used 622 annotations.
- Do not claim every historical experiment avoided proxy training. Some did not; the final routes are identified separately.
- “No pretrained transformer encoder” is accurate for the scratch encoder. “No transformers anywhere” is inaccurate for that branch, and historical translation used pretrained Marian MT.
- The annotation file is human-labelled according to the team. A previous assistant's proxy-origin claim has not been verified.
- Ashot's expert outputs are standardized using fit moments in the code and saved state. Do not copy the older handover's ref-standardization shorthand.
- Token “punctuation restoration” matches specified punctuation tokens; the code does not independently establish that each is sentence-final.
- The 0.63 and 0.69 came from separate files. They are not an observed joint submission.
- proxy is a validation proxy. Its bootstrap interval does not quantify leaderboard uncertainty.

Verified reference starting points are in [REFERENCES.md](REFERENCES.md), with a small BibTeX file alongside it. Confirm final author list, contribution attribution and competition template with the team before submission.
