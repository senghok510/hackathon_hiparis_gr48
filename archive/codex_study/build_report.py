"""Assemble the local experiment report from verified results, without fitting."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

P=Path(__file__).resolve().parent
r=pd.read_csv(P/'results.csv');core=r[~r.name.str.contains('_n200_|_n400_|_n622_')].copy();by=core.set_index('name')
lc=pd.read_csv(P/'learning_curve_summary.csv');ci=pd.read_csv(P/'bootstrap_ci.csv');delta=pd.read_csv(P/'paired_bootstrap_deltas.csv');source=pd.read_csv(P/'source_results.csv')
audit=json.loads((P/'audit.json').read_text());verify=json.loads((P/'verification.json').read_text())
training={}
for line in (P/'training_results.jsonl').read_text().splitlines():
    row=json.loads(line);training[row['name']]=row
def score(n):return f"{by.loc[n,'ccc_V']:.3f} / {by.loc[n,'ccc_A']:.3f} (mean {by.loc[n,'ccc_mean']:.3f})"
def table(d,columns):
    out=['| '+' | '.join(columns.values())+' |','| '+' | '.join(['---']*len(columns))+' |']
    for _,row in d.iterrows():
        vals=[]
        for k in columns:
            v=row[k]
            vals.append('—' if pd.isna(v) else (f'{v:.3f}' if isinstance(v,(float,np.floating)) else str(v)))
        out.append('| '+' | '.join(vals)+' |')
    return '\n'.join(out)
best=core.iloc[0];bestname=best['name'];bestci=ci.set_index('name').loc[bestname]
bestdelta=delta.set_index('name').loc[bestname]
selected=['ensemble_manual_oof_simplex','ensemble_direct_trees','direct_extra_trees','direct_lightgbm','direct_all','augment_all_ssl_semantics_to_nrc_context','rbf_dae32','ssl_semantics_to_all_derived_predicted_features','ssl_semantics_to_all_derived','direct_glove_word','pca_all_64','scarf32','dae64','dae32','token_nrc32','token_dae32','zero_shot_nrc_mean']
summary=by.loc[selected].reset_index()
pre=[]
for f in P.glob('*_pretext_metrics.json'):
    d=json.loads(f.read_text());vals=dict(zip(d['targets'],d['r2']))
    for key in ['nrc_V_mean','nrc_A_mean','exclamation_present','question_present']:
        if key in vals:pre.append(dict(model=f.name.removesuffix('_pretext_metrics.json'),target=key,r2=vals[key]))
lcshow=lc[lc.base.isin(['direct_all','scarf32','pca_all_32','dae32','ssl_semantics_to_nrc_context','token_nrc32'])].copy()
sourcebest=source[source.name.isin(['direct_extra_trees','ensemble_manual_oof_simplex','direct_all','ssl_semantics_to_nrc_context','ssl_fr_semantics_to_punctuation_style'])]
alltable=core[['name','ccc_V','ccc_A','ccc_mean','global_calibration_ccc_mean']].copy();alltable['dimensions']=[training.get(n,{}).get('dimensions','') for n in alltable.name]
weights=json.loads((P/'models'/'ensemble_weights.json').read_text())
ensemble_gap=json.loads((P/'ensemble_comparison.json').read_text())
weightrows=pd.DataFrame({'model':weights['members'],'valence_weight':weights['weights'][0],'arousal_weight':weights['weights'][1]})
text=f'''# Parliamentary affect experiments

The strongest validation proxy result in this run is `{bestname}`: **{score(bestname)}**. Its 95% cluster-bootstrap interval for the mean CCC is **[{bestci['mean_low']:.3f}, {bestci['mean_high']:.3f}]**. The direct Extra Trees control scores **{score('direct_extra_trees')}**. Compact representations help some restricted baselines, but the complete supplied feature set remains a strong foundation.

This run evaluated **{len(core)} model configurations and {len(r)-len(core)} additional label-budget fits**. All final supervised fits use genuine manual annotations. **No proxy target values were used to train representations, regression heads, select ridge penalties, or fit ensemble weights.** The only external pretrained model added in this run is GloVe 6B 50d. Neural encoders were initialized from scratch.

## Main results

Every number below is Lin's CCC against the 3,728 rows in `y_test_1pct_mock_rescaled.csv`, after matching the predictions to V mean 0.485 and population SD 0.081, and A mean 0.518 and population SD 0.079. The displayed mean is the arithmetic mean of the two CCCs for comparison; the organizers' aggregation rule is unknown.

{table(summary,{'name':'Configuration','ccc_V':'Valence CCC','ccc_A':'Arousal CCC','ccc_mean':'Mean CCC'})}

![Comparison of representative methods](<{P/'comparison.png'}>)

The best observed model improves on all-feature ridge by {best['ccc_mean']-by.loc['direct_all','ccc_mean']:.3f} mean CCC. A paired bootstrap over normalized-text groups gives an interval of [{bestdelta['delta_mean_low']:.3f}, {bestdelta['delta_mean_high']:.3f}] for that difference. This interval concerns agreement with the validation proxy. Trying many configurations on the same proxy set also makes the maximum observed score an optimistic estimate of future performance.

## What the experiments suggest

1. **Keep a direct-feature supervised control.** With only 622 labels, Extra Trees and shallow LightGBM outperform the standalone bottlenecks tested here. A small supervised head can already use the dictionary statistics, discourse features, punctuation, and TF-IDF directions effectively.
2. **Use self supervision as an auxiliary representation.** Adding a learned NRC/context representation to all supplied features gives {score('augment_all_ssl_semantics_to_nrc_context')}, versus {score('direct_all')} for the ridge control. Compare this improvement with the stronger tree controls before choosing a submission.
3. **Predicting lexical sentiment is not sufficient for excerpt sentiment.** The GloVe-to-NRC MLP reconstructs NRC means well, yet its standalone head scores {score('ssl_glove_to_nrc')}. The observed NRC means without manual fitting score {score('zero_shot_nrc_mean')}. Token intensity, speech acts, negation, and transcript style require additional information or human anchoring.
4. **Punctuation pretexts need a language check.** Exclamation marks occur in 24.6% of Assemblée excerpts and 25.3% of Sénat excerpts, versus 0.35% of Commons excerpts and 0.17% of Congress excerpts. The all-source punctuation/style latent scores {score('ssl_semantics_to_punctuation_style')}; the French-only variant scores {score('ssl_fr_semantics_to_punctuation_style')}. These targets capture transcription practice as well as affect.
5. **A stronger reconstruction objective does not guarantee a better downstream representation.** PCA, denoising, family masking, a variational bottleneck, and contrastive learning retain different information. Their downstream scores, rather than reconstruction losses, should guide further work.

The strongest standalone feature-prediction variant uses the 164 decoded multitask outputs: {score('ssl_semantics_to_all_derived_predicted_features')}, compared with {score('direct_glove_word')} for ridge on its exact raw inputs. The 64-dimensional bottleneck itself gives {score('ssl_semantics_to_all_derived')}. The pretrained decoder therefore supplies a useful nonlinear feature expansion for the final linear head in this experiment.

The compact DAE32 latent scores {score('dae32')} with a linear readout but {score('rbf_dae32')} with an RBF readout. Some useful information is therefore present in the small latent without being linearly accessible. A weak linear-probe score alone does not establish that the encoder discarded the relevant signal.

## Data and separation of labels

Both supplied feature CSVs are used as an unlabeled corpus: **869,896 train rows plus 372,812 test rows**, totaling **1,242,708**. The 214 supplied numeric features are joined by ID to 64 word-SVD and 64 character-SVD coordinates. IDs, dates, text, and source identifiers are excluded from predictive inputs, apart from the explicit source-only control.

The remote raw-feature and text caches were checked against the supplied CSVs with complete numeric fingerprints at float32 precision and complete text/metadata fingerprints. Both SVD Parquet files and the French translation Parquet also matched their supplied copies by SHA-256. `source_manifest.json`, `remote_manifest.json`, and `token_provenance.json` record provenance. Original files were left intact.

Both `sample_x_test.csv` and `sample_x_test_with_proxy.csv` actually contain 10,000 IDs from the main training partition. Their filenames do not identify the 3,728-row validation feature set. Every primary evaluation here instead joins the rescaled mock target IDs directly to `x_test_final.csv`. The proxy columns in the sample file were not used.

The 622 manual annotation rows contain **{audit['manual_unique_texts']} distinct normalized texts**. Five-fold stratified group cross-validation keeps identical normalized texts together and balances source where possible. It selects regularization separately for V and A. The manual labels remain on their original scale: V mean approximately 0.463 and SD 0.162; A mean approximately 0.332 and SD 0.205. For a ridge model with an intercept, positive affine rescaling of the targets would yield the same final moment-matched predictions.

The proxy set has **{audit['evaluation_unique_texts']} distinct normalized texts**. There are **no shared IDs and no identical normalized texts** between the manual and proxy sets. The strict no-overlap evaluation therefore retains all 3,728 rows. Unlabeled proxy-row features can participate in representation training, as authorized; their proxy scores do not.

The source counts in the manual set are 165 Commons, 157 Sénat, 155 Assemblée, and 145 Congress. The corresponding proxy counts are 853, 951, 990, and 934.

Ridge penalties normally range over 1, 10, 100, and 1,000, chosen by pooled manual out-of-fold correlation separately for V and A. A wider all-feature check extends to 100,000 and retains 1,000 for both targets. Frozen representations are standardized across the unlabeled corpus and clipped to ±10 before probing. Extra Trees uses 400 trees, minimum leaf size 5, maximum feature fraction 0.8, and seed 2026. LightGBM uses 250 trees, maximum depth 3, seven leaves, minimum child size 25, learning rate 0.035, and L2 penalty 10. Tree controls consume raw numeric features.

## Feature prediction methods

The semantic inputs are GloVe means alone, or GloVe means plus word TF-IDF/SVD. Character TF-IDF and all explicit punctuation, length, NRC, and context features are excluded from the punctuation pretext's inputs. The input word features treat punctuation as separators; masking an exclamation mark with a space therefore exposes no explicit exclamation coordinate to the learner.

For French rows, these semantic inputs use the existing translations. Translation word choices can retain indirect punctuation cues; the experiment masks feature access and does not regenerate translations after corrupting the original text.

The tested objectives are:

- Linear ridge from GloVe, and from GloVe plus word SVD, to the complete 32-dimensional NRC family. The predicted NRC vector becomes a compact representation, and its V/A means also form annotation-free controls.
- A 50 → 256 → 16 → 256 → 32 MLP predicting NRC statistics from GloVe means.
- A 114 → 256 → 32 encoder predicting the 60 NRC and context features, using feature corruption during training.
- A 16-dimensional encoder predicting 12 punctuation/style targets: exclamation and question presence, English-view negation, thanks, positive/negative framing, confrontation, cooperation, intensification, hedging, certainty, and uppercase fraction. This is tested on all sources and on French sources only.
- A 64-dimensional multitask encoder predicting all 164 non-GloVe, non-SVD features from GloVe and word SVD. The latent and decoded outputs are evaluated separately.
- Regularized CCA between the 178 semantic dimensions and the 60 NRC/context dimensions, followed by a linear probe on the semantic-side 32-dimensional projection.

The MLPs use standardized, clipped feature targets and mean squared error. They train for at most ten epochs, with 20,000 unlabeled rows reserved for checkpoint selection and early stopping. NRC and other derived features are pseudo-targets, never human sentiment labels. The rows in this unlabeled diagnostic split are not grouped by text, so its reconstruction statistics can benefit from repeated phrases; the downstream proxy evaluation remains separate from manual supervision.

Selected unlabeled holdout reconstruction diagnostics:

{table(pd.DataFrame(pre),{'model':'Pretext model','target':'Feature predicted','r2':'Holdout R²'})}

These R² values assess the feature-reconstruction task, not the final V/A task.

## Unsupervised latent methods

All full-feature encoders use 342 standardized numeric inputs clipped to ±8. The decoder loss gives each official feature family equal total weight so the two 64-dimensional SVD families do not dominate solely through their size.

- **PCA:** 16, 32, and 64 coordinates, for the complete feature space and the semantic-only view. The randomized decomposition is fitted to a reproducible 250,000-row corpus sample.
- **Autoencoder:** a 256-unit hidden layer, bottleneck 32 or 64, then a 256-unit decoder.
- **Denoising autoencoder:** bottlenecks 16, 32, and 64; 30% feature masking plus Gaussian noise with SD 0.05.
- **Family masking:** mask an entire randomly selected family for each row, plus 10% independent feature masking; reconstruct the complete feature vector through a 32-dimensional bottleneck.
- **Variational autoencoder:** a 32-dimensional Gaussian latent with KL weight 0.01 and corrupted inputs. The posterior mean is the downstream representation.
- **SCARF-style contrastive model:** 40% of input coordinates are replaced from other rows; symmetric contrastive cross-entropy uses temperature 0.2 and batches of 1,024. A 32-dimensional encoder is frozen after five epochs. This is an adaptation inspired by SCARF, rather than a claim to reproduce its complete published protocol.
- **Cluster distances:** distances to 32 MiniBatchKMeans centers fitted in the 178-dimensional semantic view.
- **Nonlinear probes:** RBF kernel ridge on frozen DAE32 and PCA32 latents, with kernel width and penalty selected only through manual group cross-validation.

AdamW uses learning rate 0.001 and weight decay 0.0001. Tabular neural models use seed 2026. The limited label-budget repeats below change the labeled subset, not neural initialization; they do not establish seed stability of representation training.

## Token representations

The token models use frozen **GloVe 6B 50d**, not a larger pretrained text encoder. The English text view uses original English excerpts and the supplied translated French map. Unicode-letter tokenization, lowercasing, and omission of out-of-vocabulary words match the GloVe procedure. At most 64 known tokens are kept, sampled evenly across long excerpts.

The direct controls pool each token coordinate with mean alone, or with mean, SD, minimum, and maximum, giving 50 and 200 dimensions. The learned DeepSets-style encoder maps each token 50 → 64 → 32, concatenates mean and maximum pooling, and maps 64 → 64 → 32 to the excerpt latent. It receives 25% token dropout during training. One decoder reconstructs the 100-dimensional GloVe mean/SD vector; another predicts the 60 NRC/context statistics. Both train for at most seven epochs and then freeze before ridge fitting.

Token denoising gives {score('token_dae32')}; token NRC prediction gives {score('token_nrc32')}. These models retain distributional information absent from a simple mean, but their pooling is permutation invariant. They cannot directly represent the order of negation or local syntax. The 64-token sampling can also omit emotionally important words in long excerpts.

## Label budget results

The following fits all use **ridge alpha 100**, including the 622-label comparison. At 200 and 400 labels, three subsets use seeds 2026, 2027, and 2028. The 622-label fit is a single fit to every manual row. The annotations outside a subset do not fit that subset's head or select its penalty. Feature preprocessing and the frozen representation remain label-free and use the whole corpus.

These fixed-penalty results are distinct from the main table, whose full-label ridge penalties are cross-validated. Error bars measure variation across three random subsets, not a confidence interval. Counts refer to annotation rows, including repeated texts.

{table(lcshow,{'base':'Representation','n':'Manual labels','fits':'Fits','ccc_V':'Mean V CCC','ccc_A':'Mean A CCC','ccc_mean':'Mean CCC','subset_sd':'Subset SD'})}

![Learning curves](<{P/'learning_curves.png'}>)

Complete label-budget results are in `learning_curve_summary.csv` and `results.csv`.

## Source differences

Scores below use the same globally calibrated predictions, restricted to each source. They are not separately normalized within a source. Consequently a source's CCC includes errors in that source's prediction mean and variance.

{table(sourcebest,{'name':'Configuration','source':'Source','n':'Rows','ccc_V':'Valence CCC','ccc_A':'Arousal CCC','ccc_mean':'Mean CCC'})}

The source-only control scores {score('source_only')}. Source information alone does not explain the stronger models' aggregate performance. Nevertheless, the punctuation prevalence difference makes a single universal exclamation-to-arousal rule unreliable.

Training impurity importance in Extra Trees gives high valence weight to NRC lower tails and means, with negation-scope statistics also prominent. Arousal importance concentrates on exclamation markers, length, NRC-hit count, and selected SVD directions. These importances describe the fitted trees; correlated features share or substitute for one another, so the values do not establish causal effects. `training_feature_importance.csv` and the family-removal ablations below provide the detailed evidence.

## Ensembles and selection

The direct-tree ensemble averages standardized predictions from all-feature ridge, Extra Trees, and LightGBM. Other fixed equal-weight ensembles combine a direct model with NRC pretexts, DAE32, or token NRC latents. The regularized simplex ensemble fits nonnegative weights summing to one, separately for V and A, using only manual out-of-fold predictions. A second cross-fit supplies its internal training diagnostic. Neither fixed ensemble weights nor fitted weights use proxy values.

Manual-OOF fitted weights:

{table(weightrows,{'model':'Member','valence_weight':'Valence weight','arousal_weight':'Arousal weight'})}

The manual-weighted ensemble exceeds the simple direct ensemble by only {ensemble_gap['delta_mean']:.4f} mean CCC. Their paired 95% cluster-bootstrap difference interval is [{ensemble_gap['delta_mean_low']:.4f}, {ensemble_gap['delta_mean_high']:.4f}], which includes zero. The proxy set therefore does not establish that adding the latent members improves on the simpler ensemble. Retain both candidates; the direct ensemble is a useful practical default.

The supplied file contains a usable full-test prediction for every evaluated configuration. The strongest candidates for a submission should be judged by their V and A scores individually, their source behavior, and the uncertainty intervals, rather than treating a small difference in the average as decisive.

## Calibration and verification

For unbounded predictions p, the initial calibration is μ + σ(p − mean(p))/SD(p). If clipping to [0,1] changes either requested moment, a monotone clipped affine map is solved numerically to match both. This uses only the supplied means and SDs. No proxy target values are needed for calibration.

The primary score calibrates the 3,728 prediction rows before comparing them to the rescaled proxy file, as requested. The operational check instead calibrates all 372,812 test rows and then evaluates the proxy subset. Its mean CCC appears in the final column of the complete table. Saved submission CSVs use the full-test calibration.

Every scored prediction was checked for the requested population moments. An independent implementation checked CCC against Pearson correlation multiplied by the moments-only agreement factor; the maximum discrepancy was {verify['ccc_independent_max_error']:.2e}. Submission files were read back and checked for unique, correctly ordered IDs, finite values, [0,1] bounds, and means and SDs within 1e-8. Each contains exactly 372,812 rows in the original test order.

The cluster bootstrap uses 500 paired resamples of normalized-text groups. Intervals address sampling uncertainty of this internal proxy set. They do not address disagreement between proxy and the unknown hidden labels, uncertainty in the supplied hidden moments, or the full effect of choosing among many tested configurations.

## Complete configuration results

{table(alltable,{'name':'Configuration','dimensions':'Probe dimensions','ccc_V':'Valence CCC','ccc_A':'Arousal CCC','ccc_mean':'Mean CCC','global_calibration_ccc_mean':'Full-test calibration mean CCC'})}

The additional 200/400/622-label fits are all preserved as individual rows in `results.csv`, with subset seeds in their configuration names. `learning_curve_summary.csv` aggregates them without omitting unsuccessful methods. Failed intermediate writes and a resumed CPU run do not count as evaluated models; final scores use complete, verified predictions only.

## Practical next experiments

**Highest priority:** keep the Extra Trees and shallow LightGBM controls, and retain word/character SVD plus NRC/context and punctuation/length features. Their combination already uses complementary signals. Use the manual-OOF ensemble as a candidate whose weights were chosen independently of proxy.

**For further self supervision:** use task-balanced decoders for lexical sentiment, negation scope, exclamation/question restoration, and discourse cues, with separate source-aware losses. Treat decoded scores as features alongside the original coordinates. Forbid every explicit surrogate of a masked target from the input, including character n-grams and punctuation-derived context windows. A successful pretext requires both high reconstruction quality and a demonstrated downstream gain over the corresponding raw-feature control.

**For sequential token modeling:** test a small CNN or GRU initialized from scratch over frozen GloVe, using contiguous text windows. Mask tokens or punctuation and predict NRC/context targets from the remaining context. Include order-aware negation and intensification tasks. Compare against the same pooled token moments, since a model can otherwise appear to help only by recovering statistics already cheaply available. No pretrained contextual encoder is required.

**For reliable selection:** repeat the strongest two or three representations under multiple initialization seeds and use a fresh, balanced human evaluation batch before more proxy-driven tuning. Additional manual annotation should target valence disagreements, negated positive words, emotionally intense but lexically neutral excerpts, and source/language coverage. Those examples address gaps that reconstruction of average lexical scores cannot resolve.

## Files and reproduction

- `results.csv`: every primary evaluation, plus strict-overlap and full-test-calibration checks.
- `source_results.csv`, `bootstrap_ci.csv`, and `paired_bootstrap_deltas.csv`: subgroup scores and uncertainty.
- `learning_curve_summary.csv`: all label-budget aggregates.
- `models/`: fitted ridge heads, tree models, encoder state dictionaries, PCA/CCA/clustering models, and ensemble weights.
- `predictions/`: raw predictions in original test order and manual out-of-fold predictions. A suffix such as `_n400_s2027` identifies the manual-label subset fit.
- `compact_latents/`: representations for every manual/proxy evaluation row, joined by ID.
- `full_latents/`: full-corpus DAE64, SCARF32, and NRC/context-pretext coordinates, in the row order of `meta.parquet`.
- `submissions/`: globally calibrated candidate CSVs in the supplied submission schema.
- `verification.json`, `environment_versions.json`, and the source manifests: validation and provenance.

The scripts are executable Python programs, with dependencies listed in `requirements.txt`. `prepare.py` accepts the original project through the `DEMOCRACY_DATA_ROOT` environment variable and otherwise uses the fingerprint-verified remote caches. `token_prepare.py` requires an English text view or the supplied French translation map and GloVe assets. Run preparation, `baselines.py`, `neural.py`, token preparation/model fitting, `supplement.py`, `extensions.py`, `matched_controls.py`, `evaluate.py`, `compare_ensembles.py`, and `finalize.py` in that dependency order. The corpus requires substantial temporary storage and memory; large reproducible intermediate arrays were removed after use to fit the provided container. Recreate those arrays before rerunning a stage that consumes them. `export_latents.py` reconstructs tabular latents from saved checkpoints without reading labels.

`predict_from_features.py` regenerates direct tree/ridge candidates from a supplied feature CSV or Parquet and the saved models. For example, from this experiment directory:

```bash
python predict_from_features.py ../../x_test_final.csv --model ensemble_direct_trees --output candidate.csv
```

The exact package versions used are in `environment_versions.json`; fitted Python model files should be loaded with a compatible environment. The original feature descriptions are in the supplied `Features_dictionary_EN_FR.xlsx` and `Feature families.md`. The precomputed SVD setup follows `tfidf_svd/README.md`.

Method references: [denoising autoencoders](https://icml.cc/2008/papers/592.pdf), [SCARF](https://arxiv.org/abs/2106.15147), [Deep Sets](https://arxiv.org/abs/1703.06114), and [official GloVe distribution](https://huggingface.co/stanfordnlp/glove/tree/main).
'''
(P/'REPORT.md').write_text(text)
print('Wrote',P/'REPORT.md',len(text.split()),'words')
