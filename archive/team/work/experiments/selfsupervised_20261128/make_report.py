"""Build the human-readable report and a standalone scientific comparison plot."""
from pathlib import Path
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent

NAMES={
 'existing_v2_scores2':'Existing v2 scores, calibrated', 'raw214':'Supplied 214 features',
 'all342':'Supplied + cached English SVD', 'raw214_plus_native_svd64':'Supplied + native SVD',
 'kmeans_distance32':'32 prototype distances, cached SVD', 'native_kmeans32':'32 prototype distances, native SVD',
 'pca32':'PCA 32', 'native_pca32':'Native PCA 32', 'ae16':'Autoencoder 16', 'ae32':'Autoencoder 32',
 'ae64':'Autoencoder 64', 'dae16':'Denoising autoencoder 16', 'dae32':'Denoising autoencoder 32',
 'group_dae32':'Family-masked autoencoder 32', 'native_raw_dae32':'Supplied-only masked autoencoder 32',
 'vae32':'Variational autoencoder 32', 'family_transformer32':'Family transformer 32',
 'cca32_both_views':'CCA, both views 32', 'cca32_semantic_view':'CCA, semantic view 32',
 'barlow32':'Redundancy reduction 32', 'native_barlow32':'Native redundancy reduction 32',
 'raw214_plus_barlow32':'Supplied + redundancy reduction',
 'raw214_plus_native_barlow32':'Supplied + native redundancy reduction',
 'all342_plus_barlow32':'All 342 + redundancy reduction',
 'native_token_deepsets32':'Native token DeepSets 32', 'native_token_cnn32':'Native token CNN 32',
 'native_token_transformer32':'Native token transformer 32',
 'native_masked_token_transformer32':'Token masking transformer 32',
 'source_length':'Source and length only', 'random_projection32':'Random projection 32',
 'native_auxiliary':'Native lexicon and rules only',
 'all342_plus_native_aux':'All 342 + native lexicon and rules',
 'native278_plus_native_aux':'Native 278 + lexicon and rules',
 'all342_plus_native_aux_barlow32':'All 342 + native rules + redundancy reduction',
 'native278_plus_native_aux_barlow32':'Native 278 + rules + redundancy reduction',
}

def md(headers,rows):
    return '\n'.join(['| '+' | '.join(map(str,headers))+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str,r))+' |' for r in rows])

def main():
    s=pd.read_csv(P/'probe_summary.csv');d=pd.read_csv(P/'direct_results.csv')
    inv=pd.read_csv(P/'representation_inventory.csv').set_index('method')
    v=json.loads((P/'verification.json').read_text());cov=json.loads((P/'token_coverage.json').read_text())
    pre=pd.read_csv(P/'pretext_results.csv');boot=pd.read_csv(P/'paired_cluster_bootstrap.csv')
    seq=pd.read_csv(P/'sequence_lengths.csv').set_index('source')
    alt=pd.read_csv(P/'alternate_prompt_results.csv');transfer=pd.read_csv(P/'source_transfer_results.csv')
    methods=list(s.method.unique())
    def get(name,n=400,part='mock_test',axis='V',col='ccc_mean'):
        z=s[(s.method==name)&(s.n_labels==n)&(s.part==part)&(s.axis==axis)&(s.calibration=='oof_moments')]
        return float(z[col].iloc[0]) if len(z) else float('nan')
    def cell(name,n,part,axis,sd=False):
        m=get(name,n,part,axis)
        return f'{m:.3f} ± {get(name,n,part,axis,"ccc_sd"):.3f}' if sd else f'{m:.3f}'
    order=[n for n in NAMES if n in methods]
    mainnames=[n for n in ['existing_v2_scores2','raw214','all342','raw214_plus_native_svd64',
               'all342_plus_native_aux','native278_plus_native_aux',
               'native_kmeans32','pca32','ae32','ae64','group_dae32','vae32','family_transformer32',
               'barlow32','native_barlow32','raw214_plus_barlow32','raw214_plus_native_barlow32',
               'all342_plus_barlow32','all342_plus_native_aux_barlow32','native278_plus_native_aux_barlow32',
               'native_token_deepsets32','native_token_cnn32',
               'native_token_transformer32','native_masked_token_transformer32'] if n in methods]
    main_table=md(['Representation','400 labels V CCC','400 labels A CCC'],[
        [NAMES[n],cell(n,400,'mock_test','V',True),cell(n,400,'mock_test','A',True)] for n in mainnames])
    budget=md(['Representation','200 labels V','200 labels A','400 labels V','400 labels A'],[
        [NAMES[n],*[cell(n,k,'mock_test',a) for k in [200,400] for a in ['V','A']]]
        for n in ['existing_v2_scores2','raw214','all342','native_kmeans32','barlow32','raw214_plus_barlow32','raw214_plus_native_barlow32',
                  'all342_plus_native_aux_barlow32','native278_plus_native_aux_barlow32'] if n in methods])
    weak=[n for n in methods if any(k in n for k in ['to_nrc','to_punctuation','to_context']) and not n.startswith('raw214_plus')]
    weak_table=md(['Pretext representation','V CCC at 400 labels','A CCC at 400 labels'],[
        [n,cell(n,400,'mock_test','V'),cell(n,400,'mock_test','A')] for n in weak])
    directnames=['provided_nrc_raw','provided_nrc_fixed_hedge','glove_to_nrc_ridge_fixed_hedge',
                 'glove_to_nrc_mlp_fixed_hedge','semantic_to_nrc_mlp_fixed_hedge',
                 'semantic_nrcV_punctuationA_fixed_hedge','native_token_transformer_fixed_hedge',
                 'native_token_transformer_punctuationA_fixed_hedge','existing_v2_fixed_hedge']
    dr=d[d.part=='mock_test'].set_index(['method','axis'])
    direct_table=md(['Fixed direct readout','V CCC','A CCC','V Pearson','A Pearson'],[
        [n,*[f'{dr.loc[(n,a),c]:.3f}' for c in ['ccc','pearson'] for a in ['V','A']]] for n in directnames if n in d.method.values])
    al=alt.groupby(['method','axis'])[['ccc','main_ccc']].mean()
    alt_table=md(['Representation','V main / alternate','A main / alternate'],[
        [NAMES[n],*[f'{al.loc[(n,a),"main_ccc"]:.3f} / {al.loc[(n,a),"ccc"]:.3f}' for a in ['V','A']]]
        for n in ['all342','native_kmeans32','all342_plus_barlow32','raw214_plus_native_barlow32',
                  'all342_plus_native_aux','all342_plus_native_aux_barlow32','native278_plus_native_aux_barlow32'] if (n,'V') in al.index])
    tr=transfer.groupby(['method','heldout_source','axis']).ccc.mean()
    trnames=[n for n in ['all342','native_kmeans32','all342_plus_barlow32','raw214_plus_native_barlow32',
                         'all342_plus_native_aux_barlow32','native278_plus_native_aux_barlow32'] if n in transfer.method.values]
    transfer_table=md(['Representation','Held-out parliament','V CCC','A CCC'],[
        [NAMES[n],src,*[f'{tr.loc[(n,src,a)]:.3f}' for a in ['V','A']]] for n in trnames for src in ['assemblee','senat','uk_commons','us_congress']])
    within_table=md(['Representation','Parliament','V CCC','A CCC'],[
        [NAMES[n],src,*[f'{get(n,400,"mock_test__"+src,a):.3f}' for a in ['V','A']]]
        for n in ['all342_plus_native_aux_barlow32','native278_plus_native_aux_barlow32'] if n in methods
        for src in ['assemblee','senat','uk_commons','us_congress']])
    individual=pd.read_csv(P/'probe_results.csv')
    mm=individual[(individual.n_labels==400)&(individual.calibration=='oof_moments')&individual.part.str.startswith('mock_test__')]
    mm=mm.groupby(['method','draw','axis']).ccc.mean().reset_index()
    mm.groupby(['method','axis']).ccc.agg(['mean','std']).reset_index().to_csv(P/'source_macro_summary.csv',index=False)
    b=boot[(boot.axis=='V')&boot.method.isin(['native_kmeans32','all342_plus_barlow32','raw214_plus_native_barlow32',
                                            'all342_plus_native_aux_barlow32','native278_plus_native_aux_barlow32'])]
    boot_table=md(['Representation','Reference','V CCC difference, draw 0','Text-cluster bootstrap 95% interval'],[
        [NAMES[n.method],NAMES.get(n.reference,n.reference),f'{n.delta_ccc:+.3f}',f'[{n.lower:+.3f}, {n.upper:+.3f}]'] for n in b.itertuples()])
    # Complete machine-readable summaries stay separate from the prose report.
    alltext='# All representation benchmark results\n\nEach row is a frozen representation and a ridge readout. CCC uses calibration fitted only from the 200 or 400 training labels. Values are means over five source-balanced draws.\n\n'
    for part in ['mock_test','holdout5k']:
        alltext+='## '+part+'\n\n'+md(['Method','Readout dimensions','200 V','200 A','400 V','400 A','400 V draw SD','400 A draw SD'],[
            [n,inv.loc[n,'dimensions'] if n in inv.index else 'fusion',
             *[cell(n,k,part,a) for k in [200,400] for a in ['V','A']],
             f'{get(n,400,part,"V","ccc_sd"):.3f}',f'{get(n,400,part,"A","ccc_sd"):.3f}'] for n in methods])+'\n\n'
    (P/'ALL_RESULTS.md').write_text(alltext)
    # Scientific artifact: uncertainty bars denote label-draw SD, not confidence intervals.
    plotnames=[n for n in ['all342','all342_plus_barlow32','all342_plus_native_aux','all342_plus_native_aux_barlow32',
               'native278_plus_native_aux_barlow32','raw214','raw214_plus_native_svd64','native_kmeans32','pca32','ae32',
               'group_dae32','family_transformer32','barlow32','raw214_plus_barlow32','raw214_plus_native_barlow32',
               'native_token_cnn32','native_token_transformer32','native_masked_token_transformer32'] if n in methods]
    fig,axs=plt.subplots(1,2,figsize=(13,max(7.8,len(plotnames)*.55)),sharey=True)
    yy=np.arange(len(plotnames))
    for ax,axis,color in zip(axs,['V','A'],['#265f9c','#b04f34']):
        val=[get(n,axis=axis) for n in plotnames];err=[get(n,axis=axis,col='ccc_sd') for n in plotnames]
        ax.errorbar(val,yy,xerr=err,fmt='o',color=color,ecolor=color,capsize=3,markersize=5)
        ax.axvline(get('all342',axis=axis),ls='--',lw=1,color='#777777',label='All 342 features')
        ax.set_xlim(0,.95);ax.grid(axis='x',alpha=.2);ax.set_xlabel("Lin's CCC");ax.set_title('Valence' if axis=='V' else 'Arousal')
        ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0)
    axs[0].set_yticks(yy,[NAMES[n] for n in plotnames],fontsize=9);axs[0].invert_yaxis()
    fig.suptitle('proxy research benchmark with 400 labels',fontsize=15,y=.98)
    fig.text(.5,.025,'Mean ± standard deviation over five label draws. Mock test: 3,611 rows. Dashed lines: all 342 features.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.045,1,.95]);fig.savefig(P/'benchmark.png',dpi=170,bbox_inches='tight');plt.close(fig)
    def score(n,a):return f'{get(n,axis=a):.3f}'
    text=f'''# Self supervised representations for parliamentary valence and arousal

The strongest tested research readout combines the full feature table, the team's native lexicon/rule features, and a 32-dimensional redundancy-reduction latent: mock CCC **{score('all342_plus_native_aux_barlow32','V')} valence / {score('all342_plus_native_aux_barlow32','A')} arousal** with 400 proxy labels. A branch using native SVD rather than the reconstructed translation cache reaches **{score('native278_plus_native_aux_barlow32','V')} / {score('native278_plus_native_aux_barlow32','A')}**. For a compact predictor, 32 prototype distances are a strong cheap candidate. Generic autoencoders and the current small token models do not beat the strongest tabular baselines. The choice of output scale remains a major part of CCC performance.

All sentiment-label fits below are **research simulations using proxy**. They are not eligible submission models under the stated restriction. The representation weights were learned without proxy target values and can be reused with permitted human labels. The existing submission pipeline was left unchanged.

## Evaluation and leakage controls

New pretraining uses **{v['unlabeled_rows']:,} distinct training speeches**, sampled across the entire original training file. Text grouping lowercases Unicode word tokens and removes punctuation and spacing differences. Every proxy-labeled speech group is excluded from this new pretraining corpus.

The 10,000-row labeled sample supplies only the label-selection pool. Each readout fits either 200 or 400 distinct speech groups, equally divided among the four parliaments, with five different draws. The same draws are used for every representation. An additional training-domain holdout contains **4,340 rows**; the actual mock test contains **3,611 rows**. First, 61 repeated IDs between the legacy training-domain labeled sets were consolidated; then 716 rows whose groups overlap the label-selection pool were removed. Duplicate speeches remaining within an evaluation partition retain their original row weights; the bootstrap resamples text groups.

The pre-existing SVD vectorizers and v2 baseline retain their original unlabeled training history. Excluding labeled texts from the new pretraining corpus does not retroactively exclude them from those existing vectorizers. No sentiment target is supplied to any representation-training script. The legacy v2 configuration was previously explored against proxy, so it is an established exploratory reference rather than a pristine untouched baseline.

Ridge regularization is chosen by generalized cross-validation inside the selected training labels only, separately for each axis. With that alpha fixed, five-fold out-of-fold predictions on those same labels estimate an affine mean and spread correction; predictions are then clipped to [0,1]. Alpha selection is not nested inside the calibration folds, but neither alpha nor calibration uses either evaluation target set. Raw, uncalibrated CCC, Pearson, Spearman, and RMSE are also saved. The ± values below are **standard deviations across label draws**, not confidence intervals. Separate V and A scores are retained because the official aggregation between axes is unknown.

There are {len(methods)} evaluated representations or feature fusions. This is an exploratory comparison: several results were inspected while further controls were added. The mock set is independent of fitting, but it is not an untouched final model-selection set. One seed was used for each pretraining model; five label draws do not measure pretraining-seed uncertainty.

## Main results on the mock test

{main_table}

![Comparison of representations](benchmark.png)

{budget}

The existing fixed v2 output, with no new sentiment-label fit, scores V CCC **{dr.loc[('existing_v2_fixed_hedge','V'),'ccc']:.3f}** and A CCC **{dr.loc[('existing_v2_fixed_hedge','A'),'ccc']:.3f}**. Its two-score calibrated readout is the useful control for separating calibration gains from representation gains. Much of the apparent improvement over the fixed arousal output comes from learning the proxy scale.

## Turning observed features into prediction tasks

The tested targets are the entire NRC family B (32 statistics), context family H (28 statistics), and five punctuation or stage-direction indicators. Predictors use GloVe means alone, word SVD alone, or GloVe plus word SVD. The semantic input excludes character SVD and every supplied scalar punctuation feature. Word tokenization hides punctuation; the new native token encoders also strip punctuation before creating token IDs. Thus the exclamation task cannot simply read another exclamation statistic.

Ridge uses fixed alpha 100. The nonlinear alternative is a 128-unit hidden layer, a 32-unit bottleneck, and a target head, trained with mean squared error and early stopping on feature targets. Both the bottleneck and the predicted target vector are tested as representations. These feature targets contain fixed lexical human knowledge, so this is self supervision or weak supervision at the speech level, not the absence of all prior sentiment knowledge.

{weak_table}

Direct readouts require no proxy coefficient fitting: predicted NRC V/A means supply the axes, or predicted exclamation presence supplies arousal. Fixed-scale variants use the existing hedge means/SDs, V 0.49/0.12 and A 0.46/0.15, with normal scores referenced to unlabeled training predictions. These are inherited scale assumptions, not a guarantee about the organizers' targets.

{direct_table}

Feature reconstruction and sentiment prediction are different objectives. For example, the semantic punctuation MLP achieves a mock-test exclamation ROC AUC of **{float(pre[(pre.method=='semantic_to_punctuation_mlp_targets')&(pre.part=='mock_test')&(pre.target=='exclamation_present')].auc.iloc[0]):.3f}**, yet its five predicted indicators are a weak arousal representation compared with the full feature table. Its 32-dimensional hidden layer retains more useful information than the final five outputs. Likewise, a lower NRC reconstruction loss does not establish better speech-level affect.

The practical role of these models is to smooth noisy lexical statistics or add a nonlinear feature map. They do not create information absent from their input view. The strongest current direct, unfitted predictor remains the existing composite rather than a new NRC- or punctuation-prediction head.

An additional control adds the team's existing native `lx_` lexicon scores and procedural/negation-related rules to the readout inputs. These are cached label-free features plus the existing `rule_features` formulas, not newly fitted sentiment targets. Both the cached-English and native-SVD branches are tested with and without redundancy reduction. Their results distinguish a useful latent from simply having omitted cheap linguistic features from the baseline.

## Compact latent models

**Prototypes.** MiniBatchKMeans fits 32 centers on unlabeled standardized features; each speech becomes its 32 Euclidean distances to those centers. A 32-weight ridge readout then learns how speech types relate to each target. The native branch uses the 214 supplied features plus separate 32-dimensional French and English SVD blocks. An RBF conversion of the distances was also tested; it does not improve the main distance representation consistently.

**PCA and canonical correlation.** PCA with 16, 32, and 64 dimensions, a random 32-dimensional projection, and source/length controls establish a compression baseline. Regularized linear CCA aligns a semantic view (GloVe and SVD) with NRC, framing, and context features. High agreement between views is not sufficient: the first canonical correlation is about 0.958, while its sentiment scores remain below the best prototype models.

**Autoencoders.** The dense encoder is 342 → 192 → 96 → latent, with GELU activations and a mirrored decoder. Latents of 16, 32, and 64 were tested. Standardization is fitted on unlabeled data and clipped at eight standard deviations. Reconstruction loss gives each feature family equal total weight. Denoising masks 25% of entries with small added Gaussian noise; family masking additionally removes whole families with probability 25%. The VAE uses a 32-dimensional mean representation and a KL coefficient of 0.01. Training runs for at most 20 epochs, with pretext-based early stopping.

**Family transformer.** Each of the eight feature families becomes a learned 64-dimensional token. A two-layer, four-head transformer pools these tokens through a 32-dimensional bottleneck and reconstructs the numeric table. It is trained from scratch, with family masking, for at most 25 epochs. No external transformer weights are used.

**Redundancy reduction.** A small encoder sees two feature-corrupted versions of each unlabeled speech. Its objective makes corresponding latent coordinates agree while discouraging redundant coordinates. The Barlow-style adaptation uses 32 dimensions, 30% entry masking, small Gaussian noise, off-diagonal weight 0.01, 80,000 unlabeled speeches, and 15 epochs. A separate native-SVD version controls for the cached translation branch. This objective retains useful valence information more successfully than straightforward reconstruction in this experiment. It still needs labels or an affective anchor to identify which direction is valence and which is arousal.

**Native tokens.** DeepSets, a two-layer width-three CNN, and a two-layer four-head transformer use native-language tokens, a vocabulary of 29,415 words, GloVe-50 initialization where available, and random initialization otherwise. They learn from 30,000 unlabeled speeches, using the 32 NRC statistics plus five punctuation cues as targets. Inputs retain the first and last 64 tokens; 15% token masking supplies noise. Mean/max pooling yields 32 coordinates. A separate, genuinely feature-target-free model reconstructs frozen token vectors at masked positions, uses 64-token inputs and five epochs, and reduces pooled hidden states to 32 coordinates with PCA.

These token results are limited-budget trials, with less pretraining data than the tabular models. GloVe vocabulary membership covers **{cov['en']['coverage']:.1%}** of English tokens but **{cov['fr']['coverage']:.1%}** of French tokens in the evaluation texts. Membership also does not prove that a vector represents the French meaning of a homograph. Truncation is another limitation: **{seq.loc['us_congress','fraction_truncated_128']:.1%}** of Congress excerpts exceed 128 tokens, and **{seq.loc['uk_commons','fraction_truncated_64']:.1%}** of Commons excerpts exceed the masking model's 64-token limit. The trials do not establish that sequence modeling is intrinsically unhelpful; they show that these small native models do not yet justify replacing the cheaper baselines.

## Robustness and uncertainty

The fixed first 400-label draw also exposes contextual failure cases. For `all342_plus_barlow32`, the Congress excerpt discussing catastrophes that **never happened** has predicted V 0.100 against proxy 0.734. The French idiom “Elle est pas mal, celle-là !” has predicted V 0.134 against proxy 0.684. These are examples of disagreement, not a measured causal explanation or independent human truth. `error_analysis.csv` contains the full texts and per-axis errors for that frozen readout. Predicting ordinary word-score averages does not itself teach a sequence model how negation changes the speech-level target.

With calibration labels from all four parliaments, the strongest readouts have the following per-parliament mock scores. Pooled CCC can conceal a weak source, so [the equal-weight mean of the four source CCCs](source_macro_summary.csv) is also saved as a sensitivity check; this is not assumed to be the official aggregation.

{within_table}

The paired bootstrap below fixes one 400-label draw and resamples mock-test text groups 500 times. It measures evaluation-sample uncertainty, not uncertainty from choosing a winner among many methods. Positive intervals from this exploratory screen need fresh confirmation.

{boot_table}

The alternative proxy prompt uses a generic five-level rating scale. Its raw values are divided by four, while the main nine-level prompt's values are on the established zero-to-one scale. The comparison below uses the same **863 held-out speeches** under both prompts, with readouts still fitted only to main-prompt labels.

{alt_table}

This is sensitivity to another prompt from the same model, not validation against an independent human gold standard. A gain on the main proxy target can disappear under another plausible rating convention.

For parliament transfer, 400 labels come from the other three parliaments, and prediction is tested on the omitted parliament's mock rows. Values average three draws. Unlabeled representation learning still includes all parliaments, so this tests missing calibration labels, not a completely unseen text domain.

{transfer_table}

## What to do next

1. **Keep the existing v2 predictor for a strictly speech-label-free submission.** The new direct feature-prediction heads do not replace it. Avoid treating a proxy-calibrated research score as a permitted submission score.
2. **If small human-labeled sets are allowed, prioritize a source-balanced 200–400-speech set and a simple readout.** Compare full-feature ridge including the native lexicon/rules, native prototype distances, and the feature table plus a redundancy-reduction latent on the same untouched human holdout. The native prototype model is a particularly cheap compact candidate at 200 labels; the augmented ridge models improve further at 400. No winner is established for the organizers' unknown labeling convention.
3. **Use feature prediction as auxiliary learning rather than the only target.** Predict entire missing feature families, and keep the bottleneck as well as the reconstructed statistics. For punctuation, residualize or stratify by source and speech length, then check within-source performance; recording conventions can masquerade as emotional intensity. Such residual targets are a proposed follow-up, not a completed experiment here.
4. **Improve token supervision and French vectors before enlarging a transformer.** Try in-domain French embeddings aligned through the available bilingual lexicon, histograms of token VAD scores, negation/contrast-aware pooling, and separate balanced auxiliary heads for valence, arousal, punctuation, and procedure. Use hierarchical chunk pooling to retain the middle of long speeches and match the weighted-chunk target instead of relying on head/tail truncation. Train these objectives from permitted data. These are targeted follow-ups suggested by the coverage and pretext-transfer results; length diagnostics are in `sequence_lengths.csv`.
5. **Keep affect-changing edits out of invariance objectives.** Removing a negation can reverse valence. Whole-family masking is safer than allowing one NRC statistic to copy its near-duplicate, but forcing two views to agree despite deletion of the only affective cue can also discard the desired signal. Contrastive agreement and reconstruction must be judged by held-out downstream performance.
6. **Calibrate for CCC deliberately.** CCC is `2 covariance / (prediction variance + target variance + squared mean gap)`. A good ranking can still score badly if its center or spread is wrong. Use permitted calibration labels and cross-fitted predictions; do not use evaluation target moments. An RMSE-optimal shrinkage factor is not automatically CCC-optimal.

An important input correction: the supplied `nrc_V_mean` and `nrc_A_mean` use **[0,1]**, as shown in the official dictionary and observed values. The team's local `lx_` lexicon implementation uses **[-1,1]** for its affect scores. Other family B columns include counts, fractions, and dispersions with their own units. The sentence in `Feature families.md` describing the underlying family B score coordinates as [-1,1] conflates those two representations. The dictionary was read without editing it.

## Artifacts and reproduction

- [All methods on both evaluation partitions](ALL_RESULTS.md), including every 200/400-label result.
- [Complete summary CSV](probe_summary.csv) and [individual draw metrics](probe_results.csv), including raw/calibrated CCC, Pearson, Spearman, RMSE, and source breakdowns.
- [Direct prediction results](direct_results.csv), [pretext diagnostics](pretext_results.csv), [paired bootstrap](paired_cluster_bootstrap.csv), [alternative prompt](alternate_prompt_results.csv), and [parliament transfer](source_transfer_results.csv).
- [Verification manifest](verification.json), [data manifest](data_manifest.json), [representation inventory](representation_inventory.csv), and training diagnostics in the JSON/log files.
- [Label-free encoder application](encode_features.py). `models/` holds representation weights; each `representations/` file's `e` array aligns with `eval_features` row IDs. Its `u` array is a model-specific unlabeled normalization reference, so token and tabular `u` rows must not be joined by position. The `probe_predictions_400.npz` file is research output and must not become a submission.

From this directory, in a Python environment with the packages recorded in `verification.json`:

```bash
python prepare.py
python baselines.py
python train_representations.py --stage tabular
python train_representations.py --stage tokens
python extra_representations.py
python native_prototypes.py
python native_barlow.py
python native_auxiliary.py
python masked_token_autoencoder.py
python direct_evaluation.py
python evaluate.py
python robustness.py
python pretext_diagnostics.py
python audit.py
python make_report.py
```

The reported token budgets are the CPU defaults: 30,000 speeches and six epochs for feature prediction, five epochs for token-vector reconstruction. A GPU run of the current general training script defaults to a larger budget and is a new experiment. The cached native SVD model and the supplied word/character SVD tables are prerequisites already present in the workspace. `prepare.py` builds portable pickles so data preparation and PyTorch training can use different Python environments when needed.

Example applying the native prototype encoder to new rows, without sentiment labels:

```bash
python encode_features.py --method native_kmeans32 --input /path/to/x.csv --output /path/to/latents.csv
```

For encoders that use the cached English SVD branch, add `--svd /path/to/svd_word.parquet /path/to/svd_char.parquet`.

All completed experiments ran locally. Automatic approval review rejected copying the prepared speech data to the supplied GPU host, so no experiment data was transferred there. No external inference or labeling API was called, no leaderboard submission was made, and existing predictors and outputs were preserved.

## Primary references

- [Denoising autoencoders, Vincent et al.](https://doi.org/10.1145/1390156.1390294): corrupted-input reconstruction as representation learning.
- [VIME, Yoon et al.](https://proceedings.neurips.cc/paper_files/paper/2020/file/7d97667a3e056acab9aaf653807b4a03-Paper.pdf): tabular self supervision using reconstruction and mask estimation. The models here use masking/reconstruction, not the complete VIME method.
- [Barlow Twins, Zbontar et al.](https://proceedings.mlr.press/v139/zbontar21a/zbontar21a.pdf): agreement and redundancy reduction across two corrupted views. The tabular adaptation above is a small custom implementation.
- [Deep canonical correlation analysis, Andrew et al.](https://proceedings.mlr.press/v28/andrew13.html): related nonlinear cross-view representation learning. The tested CCA here is linear and regularized.
- [NRC VAD resource](https://saifmohammad.com/WebPages/nrc-vad.html): word and multiword affect norms, which are distinct from speech-level affect targets.
'''
    (P/'REPORT.md').write_text(text)
    print('wrote REPORT.md, ALL_RESULTS.md, benchmark.png;',len(methods),'methods')

if __name__=='__main__':main()
