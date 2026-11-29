# Parliamentary sentiment submissions and Ashot integration

The current leaderboard leaders are **Valence 0.63** from `pred_test_v3_manual_blend.csv` and **Arousal 0.60** from `two_feature_rescaled.csv`. Ashot's strongest transferable result is the multiview expert architecture with **tanh shaping for arousal**. Four new submission files are prepared. The two blends reach approximately **V 0.699 / A 0.845** on the required rescaled validation proxy. Their arousal gains over their own existing components are positive in grouped bootstrap comparisons; they do not beat the current best file's proxy result of **0.737 / 0.856**.

Coverage: all **20 leaderboard entries**, all **519 raw archived Ashot prediction signals**, the **11 supplied notebooks**, their shared Python files, and the result folders for experiments **02 through 14**. Date: **29 November 2026, Europe/Paris**. The new files are prepared locally and have not been submitted.

## Evaluation and calibration

The only evaluation targets are the 3,728 rows of [y_test_1pct_mock_rescaled.csv](</home/nucrow/W/HiParis/Hickathon Work/y_test_1pct_mock_rescaled.csv>). All four copies found in the workspace have identical SHA-256 hashes. The actual target file has V mean **0.4847**, population SD **0.0811**, and A mean **0.5181**, population SD **0.0788**. Those values are left intact. Predictions always use the prescribed **V 0.485 / 0.081** and **A 0.518 / 0.079**.

For score s, calibration is `mu + sd * (s - mean(s)) / std(s, ddof=0)`. Lin's CCC is `2*cov(y,p) / (var(y)+var(p)+(mean(y)-mean(p))**2)`, using population moments. No proxy values fit models, shapes, or blend weights in this integration.

Two scopes are explicit. **Mock moment matched** is the primary comparison: join by ID, rescale the 3,728 predictions to the prescribed moments, then calculate CCC. **Full test moment matched** describes the actual submission: rescale across all 372,812 predictions, then evaluate its unchanged values on the proxy IDs. The latter is included beside each new candidate. The differences are small but these procedures are not interchangeable. Per-source diagnostics subset the common mock-calibrated vector; they do not impose the global target moments separately on each parliament.

The 3,728 evaluation rows contain **3,446 normalized-text groups**. Uncertainty uses 1,000 paired resamples of complete text groups, seed 20261129. Models and recipe weights remain fixed; predictions are moment matched within each resample, as in the primary estimator. These intervals measure sampling variation within this proxy set. They do not include repeated architecture selection on proxy or uncertainty about the hidden labels.

## All submitted files

The leaderboard columns below reproduce the supplied score log. Missing entries mean that no score was recorded for that axis. The proxy columns are newly recomputed after the required prediction rescaling; they are not retrospective leaderboard scores.

| File | Leaderboard V | Leaderboard A | Rescaled mock V | Rescaled mock A |
| --- | --- | --- | --- | --- |
| W1_principal.csv | 0.36 | 0.15 | 0.384 | 0.280 |
| B4_quartile4.csv | 0.10 | — | 0.411 | 0.272 |
| proxy_x2.5.csv | 0.26 | 0.15 | 0.425 | 0.383 |
| submission_P4_phi.csv | 0.18 | — | 0.386 | 0.581 |
| submission_two_feature.csv | 0.43 | 0.23 | 0.596 | 0.731 |
| submission_M3.csv | 0.28 | 0.12 | 0.403 | 0.279 |
| submission_lightgbm.csv | 0.26 | 0.09 | 0.390 | 0.245 |
| submission_gam.csv | — | 0.23 | 0.405 | 0.348 |
| arousal_ridge_stack_nrc.csv | — | 0.24 | — | 0.409 |
| T1_rangnormal.csv | — | 0.16 | 0.431 | 0.383 |
| two_feature_rescaled.csv | 0.54 | 0.60 | 0.596 | 0.731 |
| two_feature_rescaled_m045_s070.csv | 0.49 | 0.44 | 0.596 | 0.731 |
| two_feature_rescaled_m057_s070.csv | 0.33 | 0.50 | 0.596 | 0.731 |
| submission_ens_e.csv | 0.61 | 0.58 | 0.711 | 0.838 |
| ensemble_manual_oof_simplex.csv | 0.61 | 0.56 | 0.701 | 0.830 |
| pred_test_v3_manual_blend.csv | 0.63 | 0.59 | 0.737 | 0.856 |
| pca_all_64.csv | 0.51 | — | 0.599 | 0.789 |
| rbf_dae32.csv | — | 0.52 | 0.644 | 0.811 |
| pred_test_v3_candidate.csv | — | 0.41 | 0.627 | 0.767 |
| direct_extra_trees.csv | — | 0.55 | 0.685 | 0.820 |

`arousal_ridge_stack_nrc.csv` contains a constant zero Valence placeholder. It cannot be rescaled to nonzero SD, so that axis is excluded from local evaluation rather than turned into a fabricated predictor.

![Historical scores and rescaled proxy CCC](/home/nucrow/W/HiParis/Hickathon/work/analysis/ashot_integration_20261129/leaderboard_comparison.png)

### What the submission history establishes

**Calibration was the largest early gain.** The original two-feature file scored 0.43 / 0.23, and its better-calibrated version scored 0.54 / 0.60. All four versions have the same mock result after common affine normalization, **0.596 / 0.731**. Their public-score changes therefore reflect scale changes, subject to the scorer using the same hidden subset. The historical `two_feature_rescaled.csv` itself is centered at **0.500** on both axes, with SD **0.078 V / 0.070 A**; its name does not mean it already matches today's prescribed moments.

**Recent model improvements are real on the recorded leaderboard, but differ by target.** `submission_ens_e.csv` and the manual-OOF simplex ensemble both reach V 0.61. The manual Ridge/LightGBM blend reaches V 0.63 and A 0.59. PCA64 reaches only V 0.51, while DAE32 RBF reaches A 0.52 and direct Extra Trees A 0.55. The manually supervised multiview models are stronger V candidates than the tested compact standalone representations.

**Higher proxy CCC does not guarantee higher leaderboard CCC.** The two-feature A predictor scores 0.731 locally and 0.60 publicly; the manual blend scores 0.856 locally and 0.59 publicly. The known moments remove one source of error but cannot make the proxy's contextual judgments identical to the organizers' targets. No numeric leaderboard forecast is inferred from the new local scores.

`pred_test_v3_candidate.csv` is also still on its old hedge scale: actual V mean/SD **0.492524 / 0.127996**, A **0.470015 / 0.148611**. Its recorded A 0.41 is not a fair comparison with already moment-matched files. This audit evaluates it after the prescribed rescaling but does not replace its submitted artifact.

### Training provenance that changes the integration

The historical [two-feature script](</home/nucrow/W/HiParis/Hickathon/work/two_feature_submission.py>) explicitly fits quantile transforms and OLS weights on approximately **15,000 proxy-labelled rows**. The [approach note](</home/nucrow/W/HiParis/Hickathon/work/TWO_FEATURE_APPROACH.md>) confirms this. This differs from the stated current no-proxy-training protocol. Historical results remain in the comparison, but **none of the four new candidates incorporates those predictions**. The later isotonic two-feature variant likewise uses proxy targets and is excluded.

The two existing components used in the new blends are `ensemble_direct_trees.csv` and `ensemble_manual_oof_simplex.csv` from the Codex experiment. Their final supervised models and ensemble-weight fitting use **622 manual annotations**, rather than proxy. The direct ensemble combines all-feature Ridge, Extra Trees and shallow LightGBM. The simplex ensemble uses nonnegative weights fitted to manual out-of-fold predictions and includes feature-based representations and GloVe-based pooling models. Neither component needs a pretrained transformer.

The existing `submission_ens_e.csv` and current best manual-blend file use token features from transformers trained from scratch, according to their source reports and scripts. They are retained as historical comparators, not imported into the new recipes. The files named `pred_test_manual_blend.csv` and `pred_test_v3_manual_blend.csv` are byte-identical, so the latter's name should not be interpreted as proof of a separate v3-composite fusion.

Independent joins against the canonical TRAIN/TEST CSVs confirm **zero overlapping IDs and zero identical normalized texts between the 622 manual annotation rows and the proxy evaluation rows**.

## Ashot experiment review

The shared implementation samples 59,644 unlabeled TRAIN rows, split by normalized text into **45,984 fit** and **13,660 reference** rows. Feature transforms, native-language word/character TF-IDF and SVD, and Ridge students fit on the fit partition. Family composites provide linguistic pseudo-targets. Students omit their own teaching family. This prevents direct same-family teaching, although the supplied feature families remain correlated. proxy target values are read after predictions are frozen in the shared evaluation code.

V uses eight Gaussian-midrank experts. A uses seven uniform-midrank experts: NRC remains in the teaching composite while its own student is omitted from the final fusion. Native E/I coordinates and the older translated-text SVD are different feature spaces and are not substituted for one another.

The table reports newly harmonized CCC from frozen raw predictions. Different best model choices for the two axes are identified in the notes. Full per-model values are in [the 519-signal audit](</home/nucrow/W/HiParis/Hickathon/work/analysis/ashot_integration_20261129/ashot_all_models_ccc.csv>).

| Experiment | Method actually represented | Mock V CCC | Mock A CCC | Finding and limit |
| --- | --- | --- | --- | --- |
| 02 multiview | Family-balanced teachers and Ridge students outside the teacher family; native word and character SVD. | 0.543 | 0.760 | Separate ablations per axis. Raw archived scores are recalibrated locally here; these are not the README's ref-scaled CCC values. |
| 03 two feature alternatives | Fixed directional pairs, beta-binomial exclamation smoothing, lexical and procedural factors and interactions. | 0.515 | 0.665 | Shown: two-latent V and interaction A. They do not reproduce the historical proxy-fitted pair and trail the experts. |
| 04 teachers | Ridge alpha 10. V uses eight Gaussian-midrank experts; A uses seven uniform-midrank experts, dropping expert B while retaining NRC teaching anchors. | 0.534 | 0.773 | Core deployable models. Removing NRC from the teacher is a different operation from removing the NRC student from fusion. |
| 05 latent factors | PCA, MFA, FA, ICA, ridge CCA and GCCA. Orient unlabeled factors using feature-based emotional anchors. | 0.451 | 0.684 | Best new latent per axis is below 04. Unsupervised variance or covariance does not identify an emotional axis by itself. |
| 06 discourse regimes | Heuristic French and English anchors train a logistic gate on GloVe and word and character SVD; mix six regime experts. | 0.512 | 0.752 | Regime fusion trails the global expert control (0.526 / 0.759). Gate probabilities have no human regime validation. |
| 07 chunks | Sparse word and character students learn document teachers, then score 40-word or sentence chunks; test weighted, extreme and other pooling. | 0.512 | 0.749 | Best document/chunk fusion per axis still trails 04. No evidence that this is the organizers' chunk scorer. |
| 08 full test | Reconstruct and check native SVD basis, deploy 04 on 372,812 test rows, calibrate on full test. | 0.534 | 0.773 | Expert-only results shown. Legacy ensembles also include the proxy-trained two-feature model and are excluded from new submissions. |
| 09 directed teacher student matrix | 63 directed family pairs, Ridge; assess pseudo-target reconstruction separately from emotional CCC. | 0.533 | 0.772 | All-pairs fusion matches but does not improve 04. English rhetoric G alone teaches an A student fusion scoring 0.753. |
| 10 probabilistic teacher | One-factor family reliability weights and redundancy controls; students and teacher/student fusion. | 0.512 | 0.517 | Shown: delta 0.5 fusion. Strong A degradation versus conventional experts; the dominant common factor is poorly aligned with proxy emotion. |
| 11 sparse valence | Native word and character TF-IDF without SVD, 60,000 terms per view, Ridge alpha 10 on feature-based teachers. | 0.519 | — | Character full-teacher student beats its word counterpart (0.500) but trails multiview V (0.534). More dimensions alone do not solve V. |
| 12 output transforms | Identity, uniform/Gaussian ranks, tanh, arcsinh, logistic and score-fitted Yeo–Johnson; affine calibration afterward. | 0.534 | 0.800 | Local tanh normalization gives A 0.799530. Applying the transform on full test, then matching mock moments, gives 0.799072; the scope explains the difference. |
| 13 residual text analysis | Descriptive comparisons of two-feature and expert errors, length/coverage/source groups and example speeches. | — | — | Diagnostic use of proxy targets only. No error-driven gate or learned weight is fitted in this integration. |
| 14 reverse analysis | Reconstruct exclamations, title case and native SVD02 from other feature families; inspect residual signals. | 0.238 | 0.427 | Individual reconstructed features shown. Reconstruction fidelity is not emotional accuracy; native SVD02 is not the historical translated-text axis. |

**The tanh result reproduces on full predictions.** Recomputing the legacy 08 blend with tanh after its A fusion gives full-test-calibrated CCC **V 0.611216 / A 0.807788**, matching the handover's approximately 0.61122 / 0.80779. This is an audit result only because it contains the proxy-trained historical pair. Expert-only full-test tanh gives **A 0.798815** and is exported.

The improvement comes from reshaping the score relationship before restoring the same mean and variance. It is not simply a reduction in final dispersion. Tanh does not provide a useful V improvement in the archived results, so V stays on its identity shape. The coefficient is fixed at one; no lambda search is performed.

### Reproduction gaps and documentation differences

The supplied folder lacks **`schema.py`**, **`research_next.py`**, the original `processed/benchmark_cache`, and notebooks **02 and 03**, although their frozen results are present. Therefore it is not a complete package for rerunning every training cell. Full-test 08 predictions and its model bundle are present, and the new standalone integration reproduces the exports directly from frozen predictions without those missing modules.

The deployed 08 experts agree with the archived 04 experts after common calibration: maximum V/A differences are below **0.00005** on the mock rows, independently verified here. This validates use of the full prediction archive without mixing SVD bases. It does not claim an independent retraining reproduction.

The handover says some 11/12 CSVs were absent in the archives reviewed at that time; **they are present in this workspace** and all were included. Also, original experiment 02 used reference-score calibration, so its published CCC values differ from the newly harmonized mock CCC. These are scope differences rather than evidence of better retraining. The A expert's local-normalization tanh result of 0.799530 and the deployed-scope result of 0.799072 likewise use different normalization before the nonlinear transform.

## Four new submission files

Each recipe was fixed before its evaluation; no blend-weight search was performed. Let `z` standardize over the complete test prediction vector. `E_V` and `E_A` are Ashot's 08 expert-only scores, and `H_A = z(tanh(z(E_A)))`.

1. **01 identity:** V uses `z(E_V)`; A uses `z(E_A)`. This is the expert-only control.
2. **02 tanh A:** the same V and `H_A` for A. This directly tests the useful output shape.
3. **03 trees blend:** 75% standardized direct-tree-ensemble score plus 25% standardized Ashot score, per target; the Ashot A component is `H_A`.
4. **04 simplex blend:** the same fixed 75/25 construction using the manual-OOF simplex ensemble. It incorporates Ashot while retaining most of a publicly tested V model.

After fusion, each complete vector is mapped to the known moments. Tanh is applied to the Ashot A component **before blending** in 03/04, not to the entire blended model. All predictions stay within [0,1], so **no clipping** is required.

| Prepared file | Mock V CCC | Mock A CCC | Mean of V and A | Actual file CCC V / A |
| --- | --- | --- | --- | --- |
| [ashot_01_experts_identity.csv](</home/nucrow/W/HiParis/Hickathon/work/submissions/ashot_20261129/ashot_01_experts_identity.csv>) | 0.534475 | 0.773012 | 0.653743 | 0.534383 / 0.772788 |
| [ashot_02_experts_tanh_A.csv](</home/nucrow/W/HiParis/Hickathon/work/submissions/ashot_20261129/ashot_02_experts_tanh_A.csv>) | 0.534475 | 0.799072 | 0.666773 | 0.534383 / 0.798815 |
| [ashot_03_trees75_experts25.csv](</home/nucrow/W/HiParis/Hickathon/work/submissions/ashot_20261129/ashot_03_trees75_experts25.csv>) | 0.698782 | 0.844612 | 0.771697 | 0.698726 / 0.844262 |
| [ashot_04_simplex75_experts25.csv](</home/nucrow/W/HiParis/Hickathon/work/submissions/ashot_20261129/ashot_04_simplex75_experts25.csv>) | 0.699648 | 0.844548 | 0.772098 | 0.699605 / 0.844201 |

The mean column is an equal-weight summary for comparison only; it does not assert the organizers' aggregation rule.

![Candidate CCC and uncertainty](/home/nucrow/W/HiParis/Hickathon/work/analysis/ashot_integration_20261129/candidate_comparison.png)

### Improvements and uncertainty

| Candidate | Target | CCC change against its component or control | 95% paired group interval |
| --- | --- | --- | --- |
| ashot_02_experts_tanh_A | A | +0.026060 | [+0.016532, +0.037268] |
| ashot_03_trees75_experts25 | V | -0.000779 | [-0.005385, +0.003802] |
| ashot_03_trees75_experts25 | A | +0.014258 | [+0.009712, +0.018041] |
| ashot_04_simplex75_experts25 | V | -0.001852 | [-0.006614, +0.002724] |
| ashot_04_simplex75_experts25 | A | +0.014628 | [+0.010352, +0.018438] |

The new blends improve A over their own components by about **0.014–0.015**. The V changes are small and their intervals include zero. Neither blend establishes an improvement over the current best manual-blend file on this proxy. The two new blends are themselves very similar: full-test A prediction correlation is approximately **0.996**. Their fourth decimal CCC difference is not a reason to prefer one scientifically.

### Parliament differences

| Model | Assemblée A CCC | Sénat A CCC | Commons A CCC | Congress A CCC |
| --- | --- | --- | --- | --- |
| ashot_02_experts_tanh_A | 0.829 | 0.868 | 0.462 | 0.798 |
| ashot_03_trees75_experts25 | 0.847 | 0.878 | 0.613 | 0.881 |
| ashot_04_simplex75_experts25 | 0.846 | 0.875 | 0.607 | 0.884 |
| pred_test_v3_manual_blend.csv | 0.849 | 0.874 | 0.706 | 0.889 |

Ashot's A tanh score is strong in the French chambers and Congress but weaker in Commons. The hybrids improve their parent models mainly outside Commons, while the existing best file retains a substantial Commons advantage. This is a useful target for future human annotation and teacher design; the error groups are not used to fit a proxy-dependent routing rule here.

### Submission priority

Try **04 simplex blend** first: it retains most of a previously submitted model and adds the independent Ashot signal. **02 pure experts with tanh** is the more distinct alternative, especially for an arousal-only submission. **03** is a closely related reserve. **01** is an ablation control for determining whether tanh helps on the real scorer. All four are valid full-schema files, but there is little reason to spend a scarce submission budget on both nearly identical hybrids before receiving one result.

For a V-only attempt, the recorded best existing file remains a stronger candidate than Ashot's experts on both available comparisons. These exports provide an alternative modeling hypothesis and a direct A shape experiment; their proxy scores should not be represented as guaranteed leaderboard gains.

## File validation and reproducibility

All four saved CSVs have exactly **372,812 unique IDs**, in template order, with columns `id`, `valence_chunks_weighted_mean`, `arousal_chunks_weighted_mean`. Every value is finite and in [0,1]. Saved-file means and population SDs agree with the prescribed values to better than **1e-10** after decimal serialization.

| File stem | Target | Saved mean | Saved population SD | Range |
| --- | --- | --- | --- | --- |
| ashot_01_experts_identity | V | 0.485000000000 | 0.081000000000 | [0.144512, 0.770223] |
| ashot_01_experts_identity | A | 0.518000000000 | 0.079000000000 | [0.307248, 0.778184] |
| ashot_02_experts_tanh_A | V | 0.485000000000 | 0.081000000000 | [0.144512, 0.770223] |
| ashot_02_experts_tanh_A | A | 0.518000000000 | 0.079000000000 | [0.393372, 0.645669] |
| ashot_03_trees75_experts25 | V | 0.485000000000 | 0.081000000000 | [0.205199, 0.804262] |
| ashot_03_trees75_experts25 | A | 0.518000000000 | 0.079000000000 | [0.340824, 0.708372] |
| ashot_04_simplex75_experts25 | V | 0.485000000000 | 0.081000000000 | [0.219073, 0.806918] |
| ashot_04_simplex75_experts25 | A | 0.518000000000 | 0.079000000000 | [0.350984, 0.705617] |

The independent verifier uses an ID merge and the algebraically equivalent MSE form of CCC to check both reported scopes from the serialized files. It also checks main-CSV text/source alignment, manual/proxy separation, expert reproduction, and submission hashes. Input artifacts and the original leaderboard score log are unchanged. Existing diagnostic scripts that train on proxy were not executed. No GPU or SSH session was needed.

Reproduce from the project root:

```bash
.venv/bin/python Hickathon/work/analysis/ashot_integration_20261129/analyze.py
.venv/bin/python Hickathon/work/analysis/ashot_integration_20261129/verify.py
.venv/bin/python Hickathon/work/analysis/ashot_integration_20261129/make_report.py
```

The analysis needs NumPy, pandas and SciPy; the figures also need matplotlib. The verifier reads the canonical CSVs directly and does not require a Parquet engine. Environment versions and input SHA-256 fingerprints are recorded in the audit. Reproduction writes only the new integration and submission directories.

Evidence and reusable outputs:

- [Full submission catalogue](</home/nucrow/W/HiParis/Hickathon/work/analysis/ashot_integration_20261129/submission_catalog.csv>)
- [Leaderboard scores with original moments and file provenance](</home/nucrow/W/HiParis/Hickathon/work/analysis/ashot_integration_20261129/leaderboard_overview.csv>)
- [All 519 archived Ashot signals evaluated with the required CCC](</home/nucrow/W/HiParis/Hickathon/work/analysis/ashot_integration_20261129/ashot_all_models_ccc.csv>)
- [Every full-file evaluation and both calibration scopes](</home/nucrow/W/HiParis/Hickathon/work/analysis/ashot_integration_20261129/evaluation_ccc.csv>)
- [Grouped bootstrap intervals and paired differences](</home/nucrow/W/HiParis/Hickathon/work/analysis/ashot_integration_20261129/paired_bootstrap_deltas.csv>)
- [Per-source CCC](</home/nucrow/W/HiParis/Hickathon/work/analysis/ashot_integration_20261129/source_ccc.csv>)
- [Independent verification of saved files and canonical input CSVs](</home/nucrow/W/HiParis/Hickathon/work/analysis/ashot_integration_20261129/independent_verification.json>)
- [Input hashes and audit inventory](</home/nucrow/W/HiParis/Hickathon/work/analysis/ashot_integration_20261129/audit.json>)
- [Recipes and submission hashes](</home/nucrow/W/HiParis/Hickathon/work/analysis/ashot_integration_20261129/candidate_manifest.json>)
- [Reproducible analysis](</home/nucrow/W/HiParis/Hickathon/work/analysis/ashot_integration_20261129/analyze.py>)
- [Independent verifier](</home/nucrow/W/HiParis/Hickathon/work/analysis/ashot_integration_20261129/verify.py>)
