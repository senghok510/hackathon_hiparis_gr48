"""v3 label-free candidate = v2 + denoised pretext proxies. No labels, no external API at inference.

  A score = z(v2_A) + mean[ z(tok "!" restorer), z("?" predicted from English view), z(extreme-negative share
            predicted from GloVe+word TF-IDF), z(NRC-A q90 predicted from GloVe) ]
  V score = z(v2_V) + mean[ z(NRC-V q10 predicted from GloVe), -z(extreme-negative pred), -z(negation pred) ];
            procedural lines -> neutral (as in v2)
z(.) = rank-normal transform against a fixed TRAIN reference: the 15k proxy-pool train rows, whose features (never their
labels) are used; every pretext/token model was trained with those rows held out. v2's own score uses v2's
train-referenced normal score. The final composite is rank-normalised against the same reference rows and mapped
to (mean, sd): default = v2's label-free hedge (V 0.49/0.12, A 0.46/0.15); override with --v-scale/--a-scale.

Needs: out/pred_test_v2.csv (v2 at its hedge scale), ssl/data/tokfeat_base_all.parquet (token transformer
features of all test rows, box/extract_tok.py --all), the pretext LightGBMs in ssl/models/.
--translation-free: use the native-text token model (tokfeat_native*.parquet) and the pretext models trained without
our rebuilt word TF-IDF (which depends on our own opus-mt run for French rows). Same accuracy on proxy (see RESULTS_SSL.md).
Usage: python ssl/predict_v3.py <out_csv> [--translation-free] [--v-scale M SD] [--a-scale M SD]
Writes a LOCAL csv in the template format; never submits.
"""
import sys, argparse
W = '/home/nucrow/W/HiParis/Hickathon/work'
sys.path.insert(0, W); sys.path.insert(0, f'{W}/ssl')
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.special import ndtri
import v2

D = f'{W}/ssl/data'; M = f'{W}/ssl/models'
PUNCT = ('exclamation', 'question', 'punctuation', 'ellipsis', 'period', 'comma', 'semicolon', 'colon', 'dash',
         'quotation', 'parenthesis', 'interruption', 'applause', 'laughter', 'bracket', 'quote_character', 'end_')


def views(cols):
    GLOVE = [c for c in cols if c.startswith('glove_mean_')]
    TFW = [c for c in cols if c.startswith('tfidf_svd_')]
    NRC = [c for c in cols if c.startswith('nrc_')]
    CTX = [c for c in cols if c.startswith('ctx_') and not any(p in c for p in PUNCT)]
    EN = [c for c in cols if c.startswith('en_') and not any(p in c for p in PUNCT)]
    ENVIEW = GLOVE + TFW + NRC + CTX + EN
    return {'quest_all_enview': ENVIEW, 'extneg_from_glove_tfw': GLOVE + TFW, 'nrcA_q90_from_glove': GLOVE,
            'nrcV_q10_from_glove': GLOVE, 'negation_from_enview': [c for c in ENVIEW if 'negation' not in c],
            'quest_all_enview_notfw': [c for c in ENVIEW if c not in TFW], 'extneg_from_glove': GLOVE,
            'negation_from_enview_notfw': [c for c in ENVIEW if 'negation' not in c and c not in TFW]}


class Ref:
    def __init__(self, x): self.r = np.sort(np.asarray(x, float)[np.isfinite(x)])
    def __call__(self, x):
        n = len(self.r); x = np.nan_to_num(np.asarray(x, float), nan=np.median(self.r))
        lo = np.searchsorted(self.r, x, 'left'); hi = np.searchsorted(self.r, x, 'right')
        return ndtri(np.clip((lo + hi) / 2, 0.5, n - 0.5) / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out_csv'); ap.add_argument('--translation-free', action='store_true'); ap.add_argument('--v-scale', nargs=2, type=float); ap.add_argument('--a-scale', nargs=2, type=float)
    a = ap.parse_args()
    scale = dict(v2.DEFAULT_SCALE)
    if a.v_scale: scale['V'] = tuple(a.v_scale)
    if a.a_scale: scale['A'] = tuple(a.a_scale)
    # ---- reference rows (features only)
    ev = pd.read_parquet(f'{D}/eval_rows.parquet')
    ref = ev[ev.part == 'pool'].reset_index(drop=True)
    refP = ref[['id']].merge(pd.read_parquet(f'{D}/pretext_preds.parquet'), on='id', how='left')
    tf = a.translation_free
    TOKREF, TOKALL = (('tokfeat_native.parquet', 'tokfeat_native_all.parquet') if tf else ('tokfeat_base.parquet', 'tokfeat_base_all.parquet'))
    QN, EN_, NG = (('quest_all_enview_notfw', 'extneg_from_glove', 'negation_from_enview_notfw') if tf
                   else ('quest_all_enview', 'extneg_from_glove_tfw', 'negation_from_enview'))
    refT = ref[['id']].merge(pd.read_parquet(f'{D}/{TOKREF}', columns=['id', 'tok_pexcl_sum']), on='id', how='left')
    S = v2.Scorer(v2.load())
    ref_v2 = {k: S.ref[k].transform(ref[f'v2_{k}'].values) for k in 'VA'}
    # ---- test rows
    te = pd.read_parquet(f'{D}/test_feats.parquet')
    if not a.translation_free:
        te = te.merge(pd.read_parquet(f'{W}/cache/tfidf_svd/svd_word.parquet', filters=[('id', '>=', 869896)]), on='id', how='left')
    pv2 = te[['id']].merge(pd.read_csv(f'{W}/out/pred_test_v2.csv'), on='id', how='left')
    z_v2 = {'V': (pv2.valence_chunks_weighted_mean.values - scale_v2('V')[0]) / scale_v2('V')[1],
            'A': (pv2.arousal_chunks_weighted_mean.values - scale_v2('A')[0]) / scale_v2('A')[1]}
    tok = te[['id']].merge(pd.read_parquet(f'{D}/{TOKALL}', columns=['id', 'tok_pexcl_sum']), on='id', how='left')
    assert tok.tok_pexcl_sum.notna().mean() > 0.999
    V = {k: c for k, c in views(te.columns).items() if k in (QN, EN_, NG, 'nrcA_q90_from_glove', 'nrcV_q10_from_glove')}
    if tf:
        V = {k: [x for x in c if not x.startswith('tfidf_svd_')] for k, c in V.items()}
        te = te.drop(columns=[c for c in te.columns if c.startswith('tfidf_svd_')])
    P = {k: lgb.Booster(model_file=f'{M}/pretext_{k}.txt').predict(te[cols].values) for k, cols in V.items()}
    z = lambda k, x: Ref(refP[k])(x)
    compA = lambda zv2, pex, q, en, na: zv2 + np.mean([pex, q, en, na], 0)
    compV = lambda zv2, nv, en, ng: zv2 + np.mean([nv, -en, -ng], 0)
    rpex = Ref(refT.tok_pexcl_sum)
    cA_ref = compA(ref_v2['A'], rpex(refT.tok_pexcl_sum), z(QN, refP[QN]), z(EN_, refP[EN_]),
                   z('nrcA_q90_from_glove', refP.nrcA_q90_from_glove))
    cV_ref = compV(ref_v2['V'], z('nrcV_q10_from_glove', refP.nrcV_q10_from_glove), z(EN_, refP[EN_]), z(NG, refP[NG]))
    cA = compA(z_v2['A'], rpex(tok.tok_pexcl_sum), z(QN, P[QN]), z(EN_, P[EN_]), z('nrcA_q90_from_glove', P['nrcA_q90_from_glove']))
    cV = compV(z_v2['V'], z('nrcV_q10_from_glove', P['nrcV_q10_from_glove']), z(EN_, P[EN_]), z(NG, P[NG]))
    # procedural lines -> neutral valence (v2 encodes them as z_v2 == its neutral raw score; re-detect from text rules)
    from lexfeat import rule_features
    txt = te[['id']].merge(pd.read_parquet(f'{D}/test_text.parquet'), on='id', how='left')
    proc = rule_features(txt.assign(clean_text=txt.clean_text.fillna(''))).r_proc_short.values > 0
    proc_ref = ref.r_proc_short.values > 0
    cV = np.where(proc, 0.0, cV); cV_ref = np.where(proc_ref, 0.0, cV_ref)
    out = pd.DataFrame({'id': te.id.values,
                        'valence_chunks_weighted_mean': np.clip(scale['V'][0] + scale['V'][1] * Ref(cV_ref)(cV), 0, 1),
                        'arousal_chunks_weighted_mean': np.clip(scale['A'][0] + scale['A'][1] * Ref(cA_ref)(cA), 0, 1)})
    out.to_csv(a.out_csv, index=False)
    print('wrote', len(out), 'rows to', a.out_csv, out.describe().round(3).to_dict())


def scale_v2(k):   # the scale out/pred_test_v2.csv was written at (v2 default hedge)
    return v2.DEFAULT_SCALE[k]


if __name__ == '__main__':
    main()
