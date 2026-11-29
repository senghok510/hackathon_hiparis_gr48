# Evaluation and final results

## The metric and working moments

The competition uses Lin's concordance correlation coefficient for V and A in [0,1]. For prediction p and target y, using population moments,

`CCC = 2 Cov(p,y) / [Var(p)+Var(y)+(mean(p)-mean(y))²]`.

Equivalently, `CCC = Pearson(p,y) × C_b`, where `C_b = 2 sd(p) sd(y) / [sd(p)²+sd(y)²+(mean(p)-mean(y))²]`. This explains why a predictor with useful associations can score poorly when centered or scaled incorrectly. Positive affine calibration preserves its correlation and ranking. A monotonic nonlinear transform can change Pearson/CCC even if it preserves ranking.

The team's supplied working estimates are **V mean .485, SD .081** and **A mean .518, SD .079**. Treat these as calibration estimates established by the team, not as official labels supplied by the organizers. No hidden-label values are present in this package.

Primary local evaluation uses **only** `data/evaluation/y_test_1pct_mock_rescaled.csv`. Its actual empirical moments are V .4847/.0811 and A .5181/.0788. Those targets are not altered. Prediction vectors are mapped to the prescribed working moments before CCC is computed. The difference between target-file moments and working moments is small, so CCC is close to, but not exactly, Pearson after local matching.

There are two calibration scopes:

- **Mock moment matched:** join the 3,728 mock IDs, rescale those predictions to the working moments, then evaluate. This is the common model-comparison scope.
- **Full TEST moment matched:** rescale all 372,812 predictions, then restrict the unchanged output to the mock IDs. This describes the actual file-building procedure. The scores differ slightly because the subset's empirical prediction moments are not identical to the full vector's.

The original annotated submission uses sample SD at its last calibration step; the expert identity file uses population SD. The former difference is approximately 1e-7 in SD. Reproduction preserves the actual submitted vectors and the comparison routine applies the common population convention.

## Main comparison

| Model or file | Primary mock V CCC | Primary mock A CCC | Recorded leaderboard V | Recorded leaderboard A |
| --- | ---: | ---: | ---: | ---: |
| Historical two-feature, rescaled | .5962 | .7308 | .54 | .60 |
| Representation-study `submission_ens_e.csv` | .7113 | .8380 | .61 | .58 |
| Manual-OOF simplex ensemble | .7015 | .8299 | .61 | .56 |
| Final annotated Ridge/LightGBM blend | **.7374** | **.8561** | **.63** | .59 |
| Ashot expert-only identity | .5345 | .7730 | not supplied | **.69** |
| Ashot expert-only with A tanh | .5345 | .7991 | not supplied | .66 |

The user reported no V improvement from the Ashot submissions without providing numerical V scores. Blank or absent scores must remain absent. The leaderboard log includes 22 files; `results/leaderboard_scores.csv` is the current record. The original 20-file integration report predates the identity/tanh public results and is a historical snapshot.

The two best recorded target scores, **.63 V** and **.69 A**, come from different submitted files. No jointly scored combined file or overall official aggregate is claimed. If the paper reports their mean, it must label it as an arithmetic summary of separately observed target results, not an official joint submission score.

## Calibration history

The original two-feature file scored .43 V/.23 A. Its better-centered/scaled version scored .54/.60. After common local affine normalization the variants have the same .5962/.7308 mock scores. That is strong evidence that output moments were a major early bottleneck. The historically named `two_feature_rescaled.csv` actually has means .500 on both axes and SDs .078 V/.070 A, not today's working moments.

The two-feature script also fits OLS weights on roughly 15k proxy labels. It is a historical supervised baseline and is excluded from the final Ashot expert-only route. A later isotonic variant also trains on proxy. It would be inaccurate to describe all historical experiments as never training on proxy; the accurate statement concerns the specific final methods and their target sources.

## Output shape and the proxy reversal

For Ashot, define `z=(s-mean(s))/sd(s)` on full TEST. The tanh variant uses `tanh(z)`, then restores the same final mean/SD. Thus the comparison changes score spacing while retaining the same ranking and intended final moments.

On the proxy, tanh improves A from **.7730 to .7991**, about **+.0261**. On the hidden scorer, it reduces A from **.69 to .66**, a **-.03** difference. This reverses the local preference. It supports identity for this architecture on the observed leaderboard, not a universal theorem against tanh or every compressive transform.

This comparison also shows why a stronger proxy result cannot be used as a direct hidden-score forecast. The annotated model has the best proxy A score in this comparison (.8561) but is below Ashot identity on the leaderboard (.59 versus .69). Exact moment matching cannot eliminate scorer disagreement about contextual emotion.

## Uncertainty and source diagnostics

The integration uses 1,000 paired resamples of the **3,446 normalized-text groups**, with seed 20261129. Scores are fixed, and predictions are recalibrated inside each draw as in the primary estimator. These intervals describe proxy-set sampling variation; they do not correct for the many proxy-informed design comparisons or provide confidence intervals for the hidden scorer.

The tanh proxy gain has a paired 95% interval approximately **[+.0165,+.0373]**. The subsequent hidden result falls in the opposite direction because it is a different target/scorer problem. The interval is not invalidated; its scope was limited to proxy agreement.

Fixed 75/25 Ashot blends with existing manually supervised ensembles gained approximately .014–.015 A CCC locally, with paired intervals above zero, while V changes were small. They did not beat the best existing annotated model on the proxy. Public scores for those hybrid files were not supplied.

| Model, A CCC on the mock | Assemblée | Sénat | Commons | Congress |
| --- | ---: | ---: | ---: | ---: |
| Annotated final blend | .849 | .874 | .706 | .889 |
| Ashot identity experts | .814 | .832 | .416 | .729 |
| Ashot tanh experts | .829 | .868 | .462 | .798 |

These subset metrics use the common globally mock-calibrated predictions. They do not separately force every source to the global moments. Source composition, transcript convention and score offsets therefore matter. No per-source public breakdown is known.

## What can be concluded

The recorded results support calibrated output moments, annotation-based V learning, a strong weakly supervised multiview A model, and a concrete example of proxy/hidden-scorer shape disagreement. They do not establish the organizers' chunk scorer, exact translation engine, hidden target marginal shape, causal denoising, independent selection over all experiments, or universal superiority of a model family. The paper should state those narrow results directly.
