# Parliamentary speech clustering analysis

The data contain meaningful topic clusters and strong clusters of parliamentary speech acts. They do **not** naturally separate into a clean map of valence and arousal. Clustering the original feature mixture mostly recovers parliament, length, punctuation and procedure. Native topic representations make health, education, energy, agriculture, housing and other policy themes much more visible. The clusters also expose concrete artifacts in the supplied affect and framing features.

This study covers **121 configurations across 10 representations**, plus seed repeats, using **177,265 distinct speeches**. Every configuration has saved assignments, a fitted model, keywords, feature profiles and central/random examples: **3,960 cluster profiles** in total. No sentiment targets entered representation preparation or cluster fitting. A separate research experiment tests memberships against proxy with 200 or 400 labels.

Start with [the interactive cluster atlas](cluster_atlas.html). It defaults to the English topic representation with full k-means at k=32. The [reviewed catalogue](SEMANTIC_CATALOG.md) names all 96 clusters from three selected configurations, including mixed, procedural and misleading groups. [All numerical results](ALL_RESULTS.md) include every configuration and every proxy readout.

## What the clusters mean

### Policy topics emerge after reducing procedural dominance

The clearest policy clusters come from **native word/bigram TF-IDF → SVD128 → L2 normalization**, fitted separately for French and English, on speeches with at least 40 word tokens. A fixed stop list removes common function words and procedural vocabulary. This uses 65,412 English and 36,720 French speeches. It uses neither translations nor an external pretrained model.

Selected clusters from full k-means at k=32:

| Theme | Language and cluster | Speeches | Best seed Jaccard | Best GMM Jaccard |
| --- | --- | --- | --- | --- |
| Health and care | English 1 | 2,354 | 0.87 | 0.76 |
| Healthcare and medical professionals | French 19 | 1,136 | 0.78 | 0.74 |
| Energy and climate | English 18 | 1,200 | 0.86 | 0.73 |
| Energy and electricity | French 23 | 723 | 0.59 | 0.70 |
| Local government and housing | English 20 | 2,105 | 0.85 | 0.82 |
| Local government finance | French 8 | 1,027 | 0.86 | 0.78 |
| Police and crime | English 6 | 1,175 | 0.86 | 0.78 |
| Northern Ireland | English 31 | 987 | 0.97 | 0.50 |
| Agriculture and producers | French 24 | 895 | 0.53 | 0.64 |
| Social housing | French 0 | 567 | 0.87 | 0.15 |

The names are interpretations of keywords **and** central/random excerpts, not annotated ground truth. Seed Jaccard averages the best match in two additional k-means fits, measured on the same 8,000 fit-disjoint validation rows. GMM Jaccard matches a k-means cluster to its best-overlapping diagonal-GMM component at the same k, over the view's full corpus. Matches need not be one to one.

The social-housing result illustrates why these two checks matter: k-means repeatedly finds it, but GMM merges much of it into broader funding material. A recognizable theme need not have the same boundary under another density model.

At k=64, the English representation distinguishes NHS/patients from health insurance/coverage, and climate/carbon/emissions from oil/gas/energy prices. The French representation distinguishes employment/training, business, work/hours, agriculture, energy, taxation and social housing. These are useful thematic divisions, although procedural groups remain even after the stop list.

There are also clear counterexamples to interpreting every cluster as a topic. English cluster 15 gathers uses of **“new”**, including New York and new clauses. French cluster 28 gathers **“certain nombre”**. French cluster 17 groups **“lutte contre”**, mixing terrorism, fraud, discrimination, climate and even invasive species. Shared wording can unite unrelated policies.

### GloVe provides broad themes across languages

The supplied GloVe means, normalized without coordinate standardization, produce several useful pooled groups at k=32:

| Cluster | Interpretation | Speeches | Parliament composition |
| --- | --- | --- | --- |
| 0 | Care, families and public needs | 12,261 | All four parliaments |
| 4 | Money, taxation and numerical amounts | 4,473 | All four parliaments |
| 20 | Tributes, honours and remembrance | 5,826 | Mostly US Congress, with all four represented |
| 28 | Unanimous consent and adjournment | 4,001 | Mostly US Congress |

For example, central members of cluster 0 include a UK discussion of vulnerable patients and care funding, and a French discussion of nurses and elderly people receiving care at home. Cluster 4 includes French income-tax proposals and US veterans' cost-of-living adjustments. These are broad semantic associations rather than language-only partitions.

Cluster 20 is particularly relevant to affect prediction. It contains congratulations, recognition of public service, memorials and deaths. A central example honours an 18-year-old who died in a car accident; another commemorates a deceased community figure. Praise, admiration, grief and solemnity coexist. Assigning a single positive valence to this topic would erase important distinctions.

Short evaluative groups are less reliable. GloVe cluster 16 contains “Très bonnes questions !” and “Enthousiasme !”, but also legislative and incidental reactions. Cluster 27 includes “Dictature !”, “Abject !”, a money amount and proper-name fragments. It should be treated as a short-text lexical outlier group, not an anger class. Fifty speeches in the corpus have zero supplied GloVe norm; short and poorly covered texts require special care.

### Much of the strongest structure is parliamentary procedure

Word SVD64, including the rebuilt English-space representation, devotes many clusters to recurring formulas:

- Giving the floor, presenting amendments and putting amendments to a vote.
- Maintaining, withdrawing or requesting opinions on amendments.
- Yielding minutes and reserving the balance of speaking time.
- Unanimous consent, permission to revise remarks and committee meeting authorizations.
- Points of order, rollcall explanations and announcements of absent senators.
- Honorific forms such as “hon. Friend” and “hon. Gentleman”.

These are real speech-act categories and can be useful. They also explain why a large number of statistically distinct clusters does not imply a rich inventory of emotions or policy topics. Increasing k often splits a procedural family by wording, sponsor names or national conventions.

## Feature artifacts exposed by clustering

### Amendment numbers resemble negation and support resembles cooperation

Cluster 3 of combined-feature PCA32 with minibatch k-means at k=16 contains **2,347 speeches**, mostly amendment introductions. In this group:

- **98.9%** have a positive supplied `en_negation_density`.
- **98.5%** of cached English translations contain “No” followed by an amendment number.
- **99.5%** contain “support”.

An example is ID 8723, “La parole est à Mme Aurélie Filippetti, pour soutenir l'amendement n° 245.” Its cached translation is “Mrs Aurélie Filippetti has the floor to support Amendment No. 245.” Supplied `en_negation_density` and `en_cooperation_density` are both 0.1.

The same pattern appears across many introductions. This strongly suggests that amendment-number **“No.”** triggers negation, while procedural **“support”** triggers cooperation. The cached translations support this explanation; they do not independently prove the authors' exact translation and feature code. Native negation features also fire in 60.0% of this cluster, consistent with French “no” number markers contributing there too.

This matters directly for feature prediction: a model can become excellent at reconstructing negation or cooperation by learning parliamentary formulas. Such success need not indicate an improved emotion representation.

### The word floor creates an apparently low arousal group

Cluster 10 of the same model has **1,455 speeches**. Its median supplied NRC arousal is **0.23**, and mean arousal is 0.257. Of its cached translations, **85.0%** contain “floor”; **75.2%** of rows have exactly one NRC hit. **65.4%** have the exact VAD triple **(0.43, 0.23, 0.25)**.

That is the NRC VAD v1 entry for **“floor”** in the local lexicon. Example ID 32379 is “La parole est à M. Philippe Kemel.” → “Mr Philippe Kemel has the floor.” Its supplied VAD means are exactly that triple.

This is a concrete case of lexical sense and sparse coverage producing a strong affect-feature cluster. “Having the floor” is a procedural event; the lexicon's score for the word “floor” does not establish the speaker's arousal. The group is more specific than merely missing NRC values.

The calculations and examples are saved in [feature_artifact_audit.json](feature_artifact_audit.json), [amendment_number_examples.csv](amendment_number_examples.csv) and [floor_lexicon_examples.csv](floor_lexicon_examples.csv). No feature corrections were applied in this experiment.

## K means and GMM comparison

At k=32, the following associations illustrate the difference between representation choices:

| Representation and method | Source AMI | Length AMI | Silhouette |
| --- | --- | --- | --- |
| Combined PCA32, full k-means | 0.327 | 0.281 | 0.096 |
| Cached English-space word SVD64, full k-means | 0.298 | 0.164 | 0.136 |
| Supplied GloVe50, full k-means | 0.131 | 0.153 | 0.022 |
| Native English topic SVD128, full k-means | 0.170 | 0.050 | 0.052 |
| Native French topic SVD128, full k-means | 0.039 | 0.016 | 0.053 |

AMI measures association with source or length decile; it is not semantic quality. The filtered topic views also use different populations, so these rows are not a controlled attribution of improvement to one preprocessing step. Low silhouette does not invalidate the recognizable policy groups: their boundaries overlap, and the lowest-dimensional procedural distinctions can be geometrically cleaner.

![Parliament and length associations](nuisance_associations.png)

Full k-means improved separation over the minibatch fits for the word views. At k=32 in the pooled word space, silhouette rises from 0.113 to 0.136. However, partitions remain only moderately reproducible overall: full k-means k=32 seed-repeat ARIs are 0.502/0.565 for the native English topic view, 0.452/0.533 for French, and 0.549/0.476 for GloVe. Strong individual themes coexist with unstable generic groups.

GMM frequently recovers the same recognizable health, energy, policing and procedural groups, but often changes their boundaries or merges topics. Full covariance helps fit the correlated word representations statistically, without consistently yielding a more interpretable topic inventory.

**There is no defensible single optimal k from these sweeps.** Every diagonal-GMM representation prefers the largest tested count, k=64, by BIC. Full covariance changes that result: for example, the tested GloVe full-covariance models prefer k=8 over k=16. These criteria compare density models in a particular representation, not the number of meaningful parliamentary categories. BIC must not be compared across different representations or dimensions. See the [scikit-learn GMM guide](https://scikit-learn.org/stable/modules/mixture.html) and [model-selection example](https://scikit-learn.org/stable/auto_examples/mixture/plot_gmm_selection.html).

GMM posterior memberships are often near one even for semantically mixed groups. The normalized vectors do not follow an unconstrained Gaussian distribution, and covariance assumptions plus high dimensionality can create sharp assignments. Use posterior probabilities as features or descriptions of this fitted model, not as calibrated confidence that a topic or emotion is correct.

Subtracting source means helps but does not make the space source invariant. For longer speeches in cached word SVD64 at k=32, source AMI decreases from 0.367 to 0.276 for full k-means after source centering; substantial source structure remains.

![Clustering sweeps](cluster_sweeps.png)

## Utility for valence and arousal

Cluster fitting and interpretation were completed without proxy targets. A separate **research-only** readout uses hard k-means memberships or GMM posterior probabilities as inputs to linear ridge. It reuses the previous study's five source-balanced draws of 200/400 unique proxy groups from `pool10k`. Hyperparameters and OOF moment calibration use only those small labelled draws. Predictions are clipped to [0,1]. The mock test contains 3,611 rows; the other held-out part contains 4,340. These are exploratory comparisons against reused model-made targets, not official grading estimates.

Selected results on the mock test with **400 labels**, mean CCC ± SD across five draws:

| Inputs to the linear readout | Valence | Arousal |
| --- | --- | --- |
| GloVe full k-means32 memberships | 0.356 ± 0.024 | 0.671 ± 0.013 |
| Native Barlow diagonal GMM64 memberships | 0.542 ± 0.017 | 0.751 ± 0.026 |
| All342 original/rebuilt features, previous baseline | 0.615 ± 0.005 | 0.840 ± 0.015 |
| All342 + word full k-means64 memberships | 0.623 ± 0.008 | 0.840 ± 0.017 |
| All342 + combined PCA32 diagonal GMM32 memberships | **0.631 ± 0.007** | **0.845 ± 0.016** |
| Previous best feature and Barlow fusion | 0.653 ± 0.004 | 0.846 ± 0.015 |

The best cluster-only valence readout uses GMM64 over the native Barlow latent. It remains substantially worse than the continuous native Barlow representation from the previous experiment, which reached 0.619/0.804. Hard or soft categorization loses useful within-cluster information.

The combined-feature GMM probabilities add a modest nonlinear basis to the raw features: valence improves from 0.615 to 0.631 and arousal from 0.840 to 0.845 on the mock test. The other held-out part also improves, to 0.634/0.844. This is worth retaining as a candidate feature family, but it does not surpass the previous Barlow fusion. The 44 readout variants and reused evaluation targets make these exploratory gains subject to selection effects.

The topic-only filtered views were used for semantic exploration, not turned into sentiment predictors. Their excluded short interventions remain important to the full task.

## Practical consequences

1. **Keep separate information about topic and speech act.** Native topic SVD128 memberships or distances describe policy content. A broader feature space can describe procedure, questions and interruptions. A single partition mixes these axes.
2. **Use clusters for coverage and diagnostics.** If manually annotating 200–400 speeches becomes possible under the rules, sample across source, topic, procedure and short reactions, then include ambiguous/boundary cases. Sampling only central topic speeches would miss much of the difficult affect material.
3. **Audit weak targets before making them pretexts.** Remove number-marker negation and distinguish procedural uses of “support”, “yield” and “floor” from their emotional readings. Compare NRC reconstruction within speech-act groups and across coverage levels. These corrections require their own validation; they were not silently applied here.
4. **Prefer continuous information for prediction.** Cluster distances, posterior probabilities or residuals within a group can supplement the original features. Replacing the feature space with a single cluster ID loses too much information in these tests.
5. **Use 32 and 64 as complementary exploratory resolutions.** The former is easier to inspect; the latter exposes finer policy distinctions but also more wording and sponsorship artifacts. Neither is an estimate of the true number of emotions or topics.

## Scope and reproducibility

The corpus is the previous study's source-stratified sample from training, deduplicated using lowercase word-token sequences, with all proxy evaluation text groups excluded. Its source counts are UK Commons 51,474; US Congress 49,407; Assemblée 40,938; Sénat 35,446. Sizes in this report describe sampled distinct texts, not frequencies in the full dataset with repetitions.

Each cluster fit uses up to 30,000 source-balanced rows and 8,000 disjoint validation rows. The native French topic view has 28,548 fit rows. Assignments and profiles cover every row eligible for that view. Existing PCA, neural encoders and older vectorizers were fitted previously on unlabelled data; cluster validation is fit-disjoint, not a completely independent validation of all upstream preprocessing. Older full-training vectorizers may have seen evaluation text without labels. New native topic vectorizers and SVD are fitted on their cluster-fit rows only.

The main sweep uses minibatch k-means and diagonal GMM at k in {4,8,16,32,64}, with k=128 added for k-means; native topic sweeps use {8,16,32,64}. Selected views also receive full k-means fits and full-covariance GMM at k=8/16. K-means has five initializations; GMM has one plus selected seed repeats. GMM regularization is 1e-4, tolerance 1e-3 and maximum iterations 100. All 121 main configurations converged. L2-normalized-input k-means uses Euclidean distance and unconstrained centroids; it is not an implementation of exact spherical k-means.

Keywords use a separate native TF-IDF vocabulary and contrast each cluster with the mixture of parliament-specific baselines matching its composition. Feature differences use standardized original scalar features with the same source matching. Central examples minimize Euclidean distance for k-means and Mahalanobis distance for GMM; random examples are shown separately. Human interpretations cover the three k=32 configurations in the reviewed catalogue, not all 3,960 clusters.

Reproduce with the workspace Python environment containing numpy, pandas, scipy, scikit-learn, joblib and matplotlib:

```bash
python sweep.py
python topic_views.py
python sweep.py
python profile_clusters.py
python stability.py
python readouts.py  # Optional research readout that opens proxy targets
python annotations.py
python make_artifacts.py
python audit.py
```

Run these scripts from this directory or pass their absolute paths. They resolve inputs relative to their own locations. Existing outputs are reused by the sweep and profiler. The prior experiment directory and its prepared inputs are required.

The audit replays assignments from every saved model, checks profile totals, numerical finiteness and fit/validation separation, and verifies no text-group overlap with the proxy evaluation corpus. See [verification.json](verification.json). Fitted models, assignment arrays, preprocessing metadata, numerical metrics and the example CSVs remain in this directory. [selected_assignments.csv.gz](selected_assignments.csv.gz) joins eight useful configurations to the original IDs; empty cells mean a speech was outside the filtered view. Existing submission models and prediction files were not modified.

The charts were visually inspected. The HTML atlas passed strict JSON, configuration/profile-count and JavaScript syntax checks. Browser permission policy rejected opening its local preview, so its rendered browser layout and interactive controls were not visually verified.
