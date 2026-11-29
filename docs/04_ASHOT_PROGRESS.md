# Ashot multiview methodology and research progression

## Final expert method

Ashot's best recorded hidden-scorer result is the **expert-only Arousal predictor with identity output shape**, scoring **0.69**. Applying tanh before recalibration scores **0.66**, despite improving the mock. The expert architecture uses no excerpt sentiment annotations as fitting targets: its supervision comes from fixed feature-based linguistic anchors.

The final V and A architectures differ. V averages **eight Gaussian-midrank experts**, one per A/B/D/E/F/G/H/I family. A averages **seven uniform-midrank experts**, omitting family B from the final student fusion while retaining NRC-based family B in the teacher. “Remove NRC expert” and “remove NRC teaching signal” are different experiments.

The identity file's local CCC is approximately **0.5345 V / 0.7730 A**. Its V leaderboard value was not supplied; the team reported no improvement. Do not infer its V score from its mock result or from the A score. The best V method remains the team's annotated blend.

## Sampling and representations

The archived 02 configuration records a Bernoulli TRAIN sample with budget 60,000 and seed 42: **59,644 actual rows**. Normalized text uses casefolding and collapsed whitespace. A pandas text hash assigns approximately four-fifths of groups to fit, giving **45,984 fit** and **13,660 reference** rows. Identical normalized texts cannot cross this split.

The fit subset builds the native-language E/I representations. E uses word unigram/bigram TF-IDF up to 30,000 terms; I uses ordinary character 3–5 grams up to 50,000. Both use `min_df=2`, sublinear TF, float32 sparse data and 64D TruncatedSVD with five iterations and seed 42. They differ from the team's translated-text E/I coordinates in training population, analyzer, thresholds, seed and basis. The supplied numeric D/G/B/H views still use the data authors' English feature processing.

The source code fits input transforms on fit rows, applies them to reference and evaluation rows, and freezes predictions before reading proxy targets. Reference rows assess pseudo-target reconstruction and representation compatibility. **The shared `standardized(pair)` code and the saved deployed student tuples use FIT prediction mean/SD for student normalization**, not a ref-fitted normalization. The original handover's references to ref standardization should not override this observed implementation detail. Global output calibration is a separate step.

## Linguistic teachers

The exact signed anchors are in `configs/ashot_anchors.json`, copied from the archived configuration. V has 15 anchors over B/F/G/H; A has 16 over A/B/F/G/H.

| Target | Family | Anchor interpretation |
| --- | --- | --- |
| V | B | NRC V mean/q10/positive fraction positive; negative fraction negative |
| V | F | Native positive framing positive and negative framing negative |
| V | G | English positive framing, thanks and cooperation positive; negative framing and confrontation negative |
| V | H | Positive extremes and positive-high-arousal share positive; negative counterparts negative |
| A | A | Exclamation and question density positive |
| A | B | NRC A mean, q90 and high-A fraction positive |
| A | F | Native exclamation sentence fraction, terminal exclamation and interruption positive |
| A | G | Confrontation, emphasis, intensifiers and English exclamation fraction positive |
| A | H | High arousal, emotional magnitude, adjacent A change and emotional runs positive |

Each anchor receives a fit-referenced Gaussian midrank transform and column standardization, its predetermined sign, then averaging within a family and family standardization. The NRC family composite is reset to zero for rows with no NRC hits. Equal family weighting avoids counting several correlated lexical measures as independent votes.

These signs encode a weak emotional hypothesis. They are not learned official labels, and their validity is not guaranteed across transcript conventions or parliaments. The 519-signal research history used proxy to compare designs, so it is not an independently selected zero-shot benchmark.

## Out of family Ridge students

For student family k, form a teacher from all available anchor families except k. D/E/I have no direct anchor family and therefore learn the full teacher. The features in k are median-imputed and mapped using a fitted midrank distribution. For V the map is Gaussian; for A it is uniform. Every resulting input column is standardized before Ridge, controlling regularization scale across transformations.

Ridge uses **alpha 10**. Standardize each student's predictions using its fit-row mean/SD and average student scores. A omit-B fusion removes the direct NRC student without discarding NRC information from the other students' teaching targets. Full-test output calibration then maps the average to the prescribed target moments.

A Gaussian midrank is built from distinct fit values v_j and counts c_j using `u_j=(cumsum(c)_j-c_j/2)/n`, interpolation for new values, and inverse-normal CDF for the Gaussian mode. This handles ties such as zero-heavy punctuation columns explicitly. It is not the same as replacing each observed test sample by its rank among test samples.

Cross-family learning avoids direct teaching from the same block, but source/style and correlated derived features can still travel across blocks. A good teacher reconstruction R² is therefore a diagnostic of pseudo-target fidelity, not evidence of correct emotion inference.

## Experiment sequence and findings

All local numbers below refer to the rescaled mock with predictions recalibrated to the prescribed moments. They should not be mixed with the original 02 reference-calibrated tables without identifying the scope.

| Experiment | Hypothesis and implementation | Relevant local result and interpretation |
| --- | --- | --- |
| 02 multiview benchmark | Compare raw, z-score, quantile, midrank and presence/intensity transforms; Ridge across feature views | The V no-E ablation reaches 0.5434 and A no-B ablation 0.7605 after common local calibration. These are separate ablations, not the exact final 04 architecture. |
| 03 two-feature alternatives | Lexical/negation pairs, exclamation smoothing, procedural factors, fixed interactions | Two-latent V reaches 0.5151; A interaction 0.6651. These are not reproductions of the historical proxy-fitted OLS pair. |
| 04 teacher benchmark | Compare lexical/rhetorical/context/full teachers, student projections, teacher/student fusions and NRC ablations | Final V experts 0.5345; final seven A experts 0.7730. NRC helps teach A even though its own student weakens this fusion. |
| 05 latent factors | PCA, MFA, FA, ICA, ridge CCA and MAXVAR GCCA, oriented using TRAIN anchors | Best new latent V 0.4511 (PCA), A 0.6839 (ICA), below experts. Dominant unsupervised variance is not automatically an emotional axis. |
| 06 discourse regimes | Regex anchors for procedure/confrontation/gratitude/argumentation/question/interjection train a logistic gate on D/E/I | Regime fusion 0.5120/0.7520 versus global control 0.5259/0.7594. The chosen gate/offsets do not establish an improvement. |
| 07 chunk analysis | Sparse document-trained teachers are applied to 40-word or sentence chunks; compare pooling | Best document/chunk fusions about 0.5120 V / 0.7494 A. They do not reproduce an official chunk annotator. |
| 08 deployment | Reconstruct native E/I and compare to cached coordinates and 04 predictions; apply models in 5,000-row chunks | Full-test expert-only vectors reproduce the 04 architecture. Historical baseline and ensemble columns also exist but are not used in the final expert-only file. |
| 09 teacher/student matrix | Fit 63 directed teacher-family → different-student-family pairs | All-pairs fusion 0.5326/0.7719. English rhetoric G alone teaches A student fusion at 0.7527. Pseudo-target reconstruction quality is a poor proxy for emotional quality. |
| 10 probabilistic teacher | One-factor reliability weights and redundancy controls | Delta .5 teacher/student fusion 0.5120/0.5168. The fitted common factor substantially degrades A relative to conventional expert fusion. |
| 11 sparse valence | Word/character TF-IDF without SVD, 60k terms per view, Ridge on feature teachers | Full-teacher character student 0.5194 versus word 0.4996; still below eight experts. More dimensions alone are insufficient. |
| 12 output transforms | Identity, uniform/Gaussian ranks, tanh, arcsinh, logistic, score-fitted Yeo–Johnson | Local tanh A is 0.7995; the deployed full-test transform gives mock-matched 0.7991. Hidden-scorer A falls from identity 0.69 to tanh 0.66. |
| 13 residual text analysis | Inspect errors, source/length/coverage patterns and examples | Descriptive only. No gate or weight is fitted to these errors in the integration. |
| 14 reverse analysis | Reconstruct exclamation/title-case/native-SVD features from other families and inspect residuals | Individual reconstructed title case V 0.2376; exclamation A 0.4265. Redundancy and reconstruction fidelity do not establish target relevance. |

The original notebooks and all available result CSVs are in `archive/ashot/`. The 11 supplied notebooks cover 04–14; notebooks 02/03, the original cache, `schema.py` and the full `research_next.py` were absent. Frozen results for 02/03 were present. This package does not invent missing historical implementations.

## Deployment and integration

The final archived model bundle stores the native TF-IDF/SVD models, all per-view medians/rank maps/standardization values, and the Ridge models with their fit-output mean/SD. Its custom `research_next.FrozenView` dependency was missing. The portable compatibility implementation reconstructs that transform from the persisted state. It does not claim to reconstruct the other missing research functions.

The saved 08 full predictions and the archived 04 predictions differ by less than 0.00005 after common local calibration in the integration check. A separate raw-input inference test in this package validates the compatibility implementation against all TEST rows. The authoritative reference remains the saved historical bundle and prediction CSV, not a new training run.

The integration exported four candidates: identity experts, tanh A experts, and fixed 75/25 blends with two existing manually supervised ensembles. The hybrids improved local A by about 0.014–0.015 over their own components but did not beat the existing best mock result. The identity and tanh expert submissions are the only new expert leaderboard results supplied: **0.69 and 0.66 A**, respectively. Numeric leaderboard results for the hybrids were not supplied and must not be invented.

The historical two-feature baseline was excluded from all new integration recipes because its final OLS weights were fitted on roughly 15k proxy labels. The 08 archive contains such baseline/ensemble columns for reproduction of Ashot's historical comparisons; their presence in the archive does not imply their use in the final expert-only method.

## Scientific conclusion

The transferable finding is that **multiview projection of simple linguistic pseudo-targets can produce a strong hidden-scorer A predictor**, even when those pseudo-targets are weak on their own. A second finding is that **output-shape selection on proxy did not transfer**: identity wins on the leaderboard. Both variants have the same intended global moments; the difference is the nonlinear relationship between their scores and the hidden target, not a new ranking or a different target SD.

This does not prove that all compression is harmful, establish causal denoising, recover the hidden marginal shape, or demonstrate an improvement in V. The two-page paper can state the observed identity/tanh comparison directly without making those stronger claims.
