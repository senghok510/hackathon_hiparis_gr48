"""Create the standalone reevaluation report without changing the old study."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P.parent))
# Avoid importing this identically named script as the old report module.
import importlib.util
spec = importlib.util.spec_from_file_location('original_study_report', P.parent/'make_report.py')
old_report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old_report)
NAMES = old_report.NAMES


def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |']
                     + ['| '+' | '.join(map(str, row))+' |' for row in rows])


def main():
    s = pd.read_csv(P/'summary.csv')
    manifest = json.loads((P/'manifest.json').read_text())
    cal = pd.read_csv(P/'moment_calibration.csv')
    rows = pd.read_csv(P/'evaluation_rows.csv')
    moments = pd.read_csv(P/'target_moments.csv')
    overall = s[s.source.eq('all')].set_index(['method', 'n_labels', 'comparison', 'axis'])

    def value(name, n, axis, comparison='bounded', col='ccc_mean'):
        return float(overall.loc[(name, n, comparison, axis), col])

    def cell(name, n, axis, comparison='bounded', spread=False):
        v = value(name, n, axis, comparison)
        if spread:
            return f'{v:.3f} ± {value(name, n, axis, comparison, "ccc_sd"):.3f}'
        return f'{v:.3f}'

    probe_methods = sorted(s.loc[s.family.eq('probe'), 'method'].unique())
    direct_methods = sorted(s.loc[s.family.eq('direct'), 'method'].unique())
    winner = 'all342_plus_native_aux_barlow32'
    highlighted = [
        winner, 'native278_plus_native_aux_barlow32', 'all342_plus_barlow32',
        'all342_plus_native_aux', 'all342', 'raw214_plus_native_svd64',
        'raw214', 'native_kmeans32', 'barlow32', 'pca32', 'ae32', 'ae64',
        'group_dae32', 'vae32', 'family_transformer32',
        'native_token_deepsets32', 'native_token_cnn32',
        'native_token_transformer32', 'native_masked_token_transformer32',
    ]
    main_table = table(['Representation', '200 labels V', '200 labels A',
                        '400 labels V', '400 labels A'],
                       [[NAMES.get(m, m), *[cell(m, n, a) for n in [200, 400] for a in ['V', 'A']]]
                        for m in highlighted])
    compare_methods = [(winner, 400), ('all342', 400), ('native_kmeans32', 400),
                       ('existing_v2_fixed_hedge', 0), ('provided_nrc_raw', 0)]
    before_after = table(['Model', 'Original outputs / original proxy V, A',
                          'Original outputs / new proxy V, A', 'Rescaled outputs / new proxy V, A'],
                         [[NAMES.get(m, m), *[' / '.join(cell(m, n, a, comparison=c) for a in ['V', 'A'])
                           for c in ['original', 'targets_only', 'bounded']]] for m, n in compare_methods])
    direct_table = table(['Direct predictor', 'Original V', 'Original A', 'Rescaled V', 'Rescaled A'],
                         [[m, *[cell(m, 0, a, c) for c in ['original', 'bounded'] for a in ['V', 'A']]]
                          for m in sorted(direct_methods, key=lambda m: value(m, 0, 'V'), reverse=True)])
    source_table = table(['Parliament', 'Rows', 'V CCC', 'A CCC'],
                         [[source, int(rows.source.eq(source).sum()),
                           *[f'{s.loc[s.method.eq(winner) & s.n_labels.eq(400) & s.comparison.eq("bounded") & s.source.eq(source) & s.axis.eq(a), "ccc_mean"].iloc[0]:.3f}'
                             for a in ['V', 'A']]] for source in sorted(rows.source.unique())])
    moment_table = table(['Population', 'Axis', 'Rows', 'Mean', 'SD (ddof=0)'],
                         [[r.population, r.axis, r.n, f'{r.mean:.8f}', f'{r.sd:.8f}']
                          for r in moments.itertuples()])

    # Explicit rankings retain the two axes separately; the official aggregate is unknown.
    rankings = []
    for n in [200, 400]:
        for axis in ['V', 'A']:
            z = s.loc[s.family.eq('probe') & s.n_labels.eq(n) & s.source.eq('all')
                      & s.comparison.eq('bounded') & s.axis.eq(axis)].sort_values('ccc_mean', ascending=False)
            for rank, r in enumerate(z.itertuples(), start=1):
                rankings.append(dict(rank=rank, method=r.method, n_labels=n, axis=axis,
                                     ccc_mean=r.ccc_mean, ccc_sd=r.ccc_sd,
                                     pearson_mean=r.pearson_mean))
    pd.DataFrame(rankings).to_csv(P/'rankings.csv', index=False)

    all_text = '# All results with supplied target moments\n\n'
    all_text += ('Every prediction vector is calibrated globally on the 3,611-row evaluation subset to '
                 'V mean/SD = 0.485/0.081 and A = 0.518/0.079, then scored against the supplied '
                 'rescaled target file. Values below are means ± SD across five label draws. '
                 'The final outputs satisfy [0,1] and the specified moments after any clipping.\n\n')
    all_text += table(['Method', '200 V', '200 A', '400 V', '400 A'],
                      [[m, *[cell(m, n, a, spread=True) for n in [200, 400] for a in ['V', 'A']]]
                       for m in probe_methods])
    all_text += '\n\n## All 23 direct predictors\n\n'+direct_table
    all_text += '\n\n## Previous and new 400-label probe scores\n\n'
    all_text += table(['Method', 'Original V', 'Original A', 'Rescaled V', 'Rescaled A'],
                      [[m, *[cell(m, 400, a, c) for c in ['original', 'bounded'] for a in ['V', 'A']]]
                       for m in probe_methods])
    all_text += '\n\n[Per-draw, per-source metrics and all calibration variants](results.csv). '
    all_text += '[Complete aggregated metrics](summary.csv).\n'
    (P/'ALL_RESULTS.md').write_text(all_text)

    # Export concrete, ID-aligned prediction CSVs for convenient inspection.
    exports = [(winner, 'predictions_400_bounded.npz', winner+'__0', 'best_probe_400_draw0.csv'),
               ('existing_v2_fixed_hedge', 'predictions_direct_bounded.npz',
                'existing_v2_fixed_hedge', 'existing_v2_rescaled.csv')]
    for method, archive, key, filename in exports:
        pred = np.load(P/archive)[key]
        frame = rows[['id']].copy()
        frame['valence'] = pred[:, 0]
        frame['arousal'] = pred[:, 1]
        frame.to_csv(P/filename, index=False)
        assert np.isfinite(pred).all()

    plot_methods = [winner, 'native278_plus_native_aux_barlow32', 'all342_plus_barlow32',
                    'all342', 'native_kmeans32', 'pca32', 'ae64', 'family_transformer32',
                    'native_token_transformer32', 'native_masked_token_transformer32',
                    'existing_v2_fixed_hedge', 'provided_nrc_raw']
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 7.0), sharey=True)
    y = np.arange(len(plot_methods))
    for j, (ax, axis) in enumerate(zip(axes, ['V', 'A'])):
        new = [value(m, 0 if m in direct_methods else 400, axis) for m in plot_methods]
        old = [value(m, 0 if m in direct_methods else 400, axis, 'original') for m in plot_methods]
        ax.barh(y, new, color='#247c9e', height=.66, label='Rescaled outputs / rescaled proxy')
        ax.scatter(old, y, color='#e38c36', marker='D', s=32, zorder=3,
                   label='Original outputs / original proxy')
        ax.set_xlim(0, 1)
        ax.set_xlabel("Lin's CCC")
        ax.set_title('Valence' if axis == 'V' else 'Arousal', fontsize=12)
        ax.grid(axis='x', alpha=.18)
        ax.set_axisbelow(True)
        for i, v in enumerate(new):
            ax.text(v+.012, i, f'{v:.3f}', va='center', fontsize=8)
        ax.spines[['top', 'right']].set_visible(False)
    labels = [NAMES.get(m, {'existing_v2_fixed_hedge': 'Existing v2 direct',
                           'provided_nrc_raw': 'Provided NRC direct'}.get(m, m)) for m in plot_methods]
    axes[0].set_yticks(y, labels, fontsize=9)
    axes[0].invert_yaxis()
    fig.suptitle('Known-moment reevaluation on 3,611 parliamentary excerpts', fontsize=14)
    axes[1].legend(loc='lower right', fontsize=8)
    fig.text(.5, .015, 'Probes: 400 labels, five draws. Direct predictors: no proxy fit. '
             'Changed CCC does not imply changed ordering.', ha='center', fontsize=9)
    fig.tight_layout(rect=[0, .035, 1, .95])
    fig.savefig(P/'benchmark.png', dpi=170)
    plt.close(fig)

    clipping = cal.loc[cal.affine_outside.gt(0)]
    clip_table = table(['Predictor', 'Axis', 'Affine values outside [0,1]', 'Final endpoints'],
                       [[r.method, r.axis, r.affine_outside, r.bounded_endpoints]
                        for r in clipping.itertuples()])
    max_mean_error = float(np.abs(cal.final_mean-cal.axis.map({'V': .485, 'A': .518})).max())
    max_sd_error = float(np.abs(cal.final_sd-cal.axis.map({'V': .081, 'A': .079})).max())
    if (P/'validation.json').exists():
        validation = json.loads((P/'validation.json').read_text())
        max_mean_error = validation['max_mean_error']
        max_sd_error = validation['max_sd_error']
    factors = [value(winner, 400, a, col='moment_factor_mean') for a in ['V', 'A']]
    report = f'''# Reevaluation using known hidden-target moments

All **67 feature/latent combinations** and **23 direct predictors** have been rescored. The 200- and 400-label probes retain the same five source-balanced label draws and original training targets. The strongest 400-label combination remains **all 342 features + native lexicon/rules + Barlow latent**, with CCC **{cell(winner,400,'V',spread=True)} valence / {cell(winner,400,'A',spread=True)} arousal**. The existing direct v2 model reaches **{cell('existing_v2_fixed_hedge',0,'V')} / {cell('existing_v2_fixed_hedge',0,'A')}** after rescaling.

The small-label probes already had fairly good moment calibration. Their gains are modest. The direct v2 arousal output gains much more: its correlation was useful, but its previous mean/spread were a poor match to the mock labels. No representation or speech ordering was improved by this recalibration.

## Exact evaluation protocol

For every model, label budget, draw and axis independently, take the **previous model output** p on the evaluation subset, and compute:

`p_new = desired_mean + desired_sd * (p - mean(p)) / std(p, ddof=0)`

The desired values are exactly **V mean 0.485, SD 0.081; A mean 0.518, SD 0.079**. Prediction moments are estimated from the full evaluated prediction vector, without reading individual target values. All source-specific scores use this same global calibration; outputs are not independently normalized within each parliament.

The primary scores use outputs constrained to [0,1]. Every probe output remains inside [0,1] after the affine mapping. For five direct predictor variants, a few affine outputs leave that interval. In those cases, a monotone `clip(location + positive_scale * standardized_prediction, 0, 1)` mapping solves for both final mean and final SD after clipping. This avoids the loss of moment matching caused by simply clipping an affine vector. Pure affine scores and predictions are also retained as diagnostics, including their occasional invalid ranges. Maximum final mean error is **{max_mean_error:.2e}**, maximum final SD error **{max_sd_error:.2e}**.

The supplied CSV contains **3,728 IDs**. The previous study's fixed evaluation subset contains **3,611 IDs**; the other 117 were excluded because their normalized speech groups overlap the label-selection pool. This reevaluation preserves that exclusion and row order. [Excluded IDs](excluded_ids.csv) and [scored IDs, sources, groups and target values](evaluation_rows.csv) are saved. No full-3,728 score is claimed.

The target CSV is used exactly as supplied. Its moments differ slightly from the rounded requested prediction moments, and filtering to the disjoint subset changes them further:

{moment_table}

The new labels are an affine transformation of the original labels (numerical residual below 1e-15). They provide the same per-axis Pearson ordering signal; this is a calibration experiment against proxy, not additional evidence about how proxy correlates with the hidden annotations.

Lin's CCC is `Pearson_r * C_b`, with `C_b = 2*sd_pred*sd_target / (var_pred + var_target + (mean_pred-mean_target)^2)`. Because prediction moments match your stated values and the evaluated target subset is very close, the overall final moment factors are **{factors[0]:.8f} V** and **{factors[1]:.8f} A**, identical across models. Thus the new overall CCC ranking is effectively the Pearson ranking. The factor would equal one if both evaluated vectors had exactly the same moments.

## Main probe comparisons

These are **research readouts fitted to proxy**, as in the original study. They are not eligible submission models under the stated restriction. Representation weights remain label-free; this run only reproduces missing 200-label readout outputs and recalibrates predictions. Five-draw SDs quantify variation in label selection, not pretraining uncertainty.

{main_table}

## Separate the target change from the prediction change

The middle column changes only the target CSV. The final column also rescales model predictions. The first column reproduces the earlier benchmark; all three use the same 3,611 IDs.

{before_after}

![Before and after rescaling](benchmark.png)

## Direct predictors without a proxy fit

These retain their original fitted models and output definitions. No proxy label is used to fit the new output mapping; its two desired moments are supplied externally. Existing v2 remains the strongest tested direct predictor. Empirical-rank normal transforms and raw-mean transforms can differ in correlation even after identical moment matching because their relationship is nonlinear.

{direct_table}

The bounded correction is needed only here:

{clip_table}

## Parliament breakdown for the strongest 400-label probe

{source_table}

These conditional scores still contain moment penalties: matching the pooled distribution does not establish the correct distribution for each parliament. The global moment information does not identify source-specific hidden target moments.

## Reproducibility and saved outputs

The original study is unchanged. Saved 400-label outputs are reused exactly, including their original clipping and float32 precision. Previously unsaved 200-label outputs are reproduced using the original RidgeCV and out-of-fold calibration code, with the same labels, seeds and feature standardization. Maximum absolute difference from the earlier mock CCC is **{manifest['original_ccc_max_abs_error']:.2e}**. No normalization uses the training-domain holdout or its target moments.

- [All 67 probe combinations and all 23 direct predictors](ALL_RESULTS.md).
- [Aggregated metrics](summary.csv), [per-draw and per-parliament metrics](results.csv), and [separate V/A rankings](rankings.csv).
- [Calibration parameters and final moment checks](moment_calibration.csv), [saved-prediction validation](validation.json), [target moments](target_moments.csv), [run manifest](manifest.json), [reproduction checks](reproduction_checks.csv).
- [200-label bounded predictions](predictions_200_bounded.npz), [400-label bounded predictions](predictions_400_bounded.npz), [direct bounded predictions](predictions_direct_bounded.npz). Each array is in the row order of `evaluation_rows.csv`; probe keys are `method__draw`, with draw 0–4. Values are float64, columns V then A. Pure affine archives have the matching names ending `_affine.npz`.
- Convenient examples: [best 400-label probe, draw 0](best_probe_400_draw0.csv) and [existing v2 rescaled](existing_v2_rescaled.csv). These contain 3,611 mock-evaluation rows, not full hidden-test submissions. The draw-0 CSV is one fitted readout; the tables average five draws.
- Rerun with `/home/nucrow/W/HiParis/.venv/bin/python {P/'reevaluate.py'}`, then run [the report builder](make_report.py). [Evaluation source](reevaluate.py) and [execution log](reevaluate.log).

This remains an exploratory benchmark. The same mock has informed model comparisons, and matching its known moments does not establish correspondence to hidden-label rankings. For an eventual hidden-test submission, apply the chosen output mapping to that entire submission prediction vector to match its moments; the affine parameters fitted on this 3,611-row mock subset should not simply be reused.
'''
    (P/'REPORT.md').write_text(report)
    print('Wrote REPORT.md, ALL_RESULTS.md, rankings.csv, benchmark.png, and example prediction CSVs')


if __name__ == '__main__':
    main()
