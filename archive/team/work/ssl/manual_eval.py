"""Use of the 622 manual V/A annotations (../manual_V_A_annotation.csv), scored under the known-moment protocol.

The manual labels are on their own scale (0..1 in 0.1 steps; V mean 0.46 / SD 0.16, A 0.33 / 0.21), not on the hidden
test moments (V 0.485 / 0.081, A 0.518 / 0.079). Every prediction below is therefore mapped affinely onto the known
moments before scoring (CCC against y_test_1pct_mock_rescaled.csv), so the manual labels' own location/scale never
reaches the output. What the labels can still carry: (a) the ranking (what to regress on / how to weight components),
(b) relative between-parliament offsets, (c) the distribution shape. Each is tested separately.

Sections (written to results_manual.txt):
  0. sanity: manual vs proxy, in-sample shift of the self-supervised features on these (non-held-out) rows
  1. label-free scores: Pearson with the manual labels vs known-moment CCC on the mock (do the two validators agree?)
  2. supervised probes trained on manual labels (n = 100/200/400 draws, and all 622), several feature sets
  3. same probes trained on proxy pool labels at the same n (label-source gap)
  4. post-training uses: re-weighting label-free components, blending with the label-free v3, source offsets, shape
"""
import sys; sys.path.insert(0, '/home/nucrow/W/HiParis/Hickathon/work/ssl'); sys.path.insert(0, '/home/nucrow/W/HiParis/Hickathon/work')
import os, numpy as np, pandas as pd, lightgbm as lgb
from scipy.stats import spearmanr, rankdata
from scipy.special import ndtri
from sklearn.linear_model import RidgeCV
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold
from evalkit import *
import v2

OUT = '/home/nucrow/W/HiParis/Hickathon/work/ssl/results_manual' + ('_post' if os.environ.get('POST_ONLY') else '') + '.txt'
lines = []
def log(s=''):
    print(s, flush=True); lines.append(s)

ev = load()
man = pd.read_parquet(f'{D}/manual_rows.parquet')
df = pd.concat([ev, man], ignore_index=True)
part = df.part.values
TE, MAN, POOL = part == 'test', part == 'manual', part == 'pool'
srcs = sorted(df.source.unique())


def side(eval_path, man_path):
    a = pd.read_parquet(eval_path); b = pd.read_parquet(man_path)
    allf = pd.concat([a, b[~b.id.isin(a.id)]], ignore_index=True)
    r = df[['id']].merge(allf, on='id', how='left')
    assert len(r) == len(df) and r.iloc[:, 1].notna().mean() > 0.99
    return r

pre = side(f'{D}/pretext_preds.parquet', f'{D}/pretext_preds_manual.parquet')
tokb = side(f'{D}/tokfeat_base.parquet', f'{D}/manual/tokfeat_base_manual.parquet')
tokn = side(f'{D}/tokfeat_native.parquet', f'{D}/manual/tokfeat_native_manual.parquet')
tab = None
if os.path.exists(f'{D}/tab_latents2.parquet'):
    tab = df[['id']].merge(pd.read_parquet(f'{D}/tab_latents2.parquet'), on='id', how='left')
    if tab.iloc[:, 1].notna().mean() < 0.99: tab = None

meta = {'id', 'part', 'source', 'V', 'A', 'Vr', 'Ar', 'clean_text', 'date'}
PROV = [c for c in pd.read_parquet(f'{D}/test_feats.parquet').columns if c not in meta]
TF = [c for c in df.columns if c.startswith(('tfidf_svd_', 'char_tfidf_svd_'))]
V2S = ['stu_V', 'stu_A', 's6_excl', 'nproc_aligned', 'w2v_V', 'v2_V', 'v2_A', 'U1_V', 'U1_A']
V2I = V2S + [c for c in df.columns if c.startswith(('lx_', 'r_'))]
PT = [c for c in pre.columns if c != 'id']
TOKZ = ['tok_pexcl', 'tok_pexcl_sum', 'tok_pq', 'tok_pell', 'tok_cV', 'tok_cA', 'tok_cD']
TM = [c for c in tokb.columns if c.startswith(('tm_', 'tok_'))]
base = df[PROV + TF + V2I].values

# ---------------------------------------------------------------- label-free v3 composite on these rows
ref = POOL
rz = lambda x: ndtri(np.clip((rankdata_ref(x)), 1e-6, 1 - 1e-6))
def rankdata_ref(x, r=None):
    r = np.sort(np.asarray(x, float)[ref & np.isfinite(x)])
    x = np.nan_to_num(np.asarray(x, float), nan=np.median(r))
    lo = np.searchsorted(r, x, 'left'); hi = np.searchsorted(r, x, 'right')
    return np.clip((lo + hi) / 2, 0.5, len(r) - 0.5) / len(r)
S = v2.Scorer(v2.load())
zv2 = {k: S.ref[k].transform(df[f'v2_{k}'].values) for k in 'VA'}
def v3(tok):
    cA = zv2['A'] + np.mean([rz(tok.tok_pexcl_sum.values), rz(pre.quest_all_enview.values),
                             rz(pre.extneg_from_glove_tfw.values), rz(pre.nrcA_q90_from_glove.values)], 0)
    cV = zv2['V'] + np.mean([rz(pre.nrcV_q10_from_glove.values), -rz(pre.extneg_from_glove_tfw.values),
                             -rz(pre.negation_from_enview.values)], 0)
    cV = np.where(df.r_proc_short.values > 0, 0.0, cV)
    return {'V': cV, 'A': cA}
V3 = v3(tokb)

# ---------------------------------------------------------------- 0. sanity
log('== 0. sanity')
for t in 'VA':
    y = man[t]
    log(f'manual {t}: mean {y.mean():.3f} sd {y.std():.3f} skew {pd.Series(y).skew():.2f}; '
        f'proxy pool {t}: mean {ev[t][ev.part=="pool"].mean():.3f} sd {ev[t][ev.part=="pool"].std():.3f} '
        f'skew {ev[t][ev.part=="pool"].skew():.2f}; mock rescaled skew {ev[t+"r"][ev.part=="test"].skew():.2f}')
ov = man[['id', 'V', 'A']].merge(ev[ev.part == 'pool'][['id', 'V', 'A']], on='id', suffixes=('_man', '_proxy'))
log(f'{len(ov)} manual rows are also proxy pool rows: r(V) {np.corrcoef(ov.V_man, ov.V_proxy)[0,1]:.3f}, '
    f'r(A) {np.corrcoef(ov.A_man, ov.A_proxy)[0,1]:.3f}')
log('per-source mean in SD units of the pooled labels (manual | proxy pool | mock):')
for t in 'VA':
    zm = (man[t] - man[t].mean()) / man[t].std()
    pj = ev[ev.part == 'pool']; zj = (pj[t] - pj[t].mean()) / pj[t].std()
    mj = ev[ev.part == 'test']; zt = (mj[t] - mj[t].mean()) / mj[t].std()
    log(f'  {t}: ' + '  '.join(f'{s[:6]} {zm[man.source == s].mean():+.2f}|{zj[pj.source == s].mean():+.2f}|'
                               f'{zt[mj.source == s].mean():+.2f}' for s in srcs))
# in-sample shift: does a pretext/token output track its own target better on these (seen in SSL training) rows than
# on the mock test rows (never seen)?  pretext targets are provided features, so this is label-free.
log('in-sample check (r between a self-supervised output and the feature it was trained to predict; manual rows were '
    'not held out of SSL training, test rows were):')
FRm = df.source.isin(['assemblee', 'senat']).values
for name, pred, target, mask in [
        ('tok_pexcl_sum vs native "!" fraction (FR)', tokb.tok_pexcl_sum.values, df.native_exclamation_sentence_fraction.values, FRm),
        ('quest_all_enview vs "?" fraction', pre.quest_all_enview.values, df.native_question_sentence_fraction.values, None),
        ('nrcV_q10_from_glove vs nrc_V_q10', pre.nrcV_q10_from_glove.values, df.nrc_V_q10.values, None),
        ('extneg_from_glove_tfw vs extreme-neg', pre.extneg_from_glove_tfw.values, df.ctx_extreme_negative_fraction.values, None),
        ('negation_from_enview vs negations', pre.negation_from_enview.values, df.native_negations_density.values, None)]:
    m = np.ones(len(df), bool) if mask is None else mask
    rr = {k: np.corrcoef(pred[m & w & np.isfinite(target)], target[m & w & np.isfinite(target)])[0, 1]
          for k, w in (('manual', MAN), ('test', TE), ('pool', POOL))}
    log(f'  {name:46s} manual {rr["manual"]:.3f}  test {rr["test"]:.3f}  pool(held out) {rr["pool"]:.3f}')

# ---------------------------------------------------------------- 1. label-free scores: two validators
log('\n== 1. label-free scores: Pearson with manual labels (622) vs known-moment CCC on the rescaled mock')
log(f'{"score":34s} {"t":2s} {"r manual":>8s} {"sp manual":>9s} | {"mock ccc":>8s} {"gauss":>6s}')
LF = {'V': {'v2_V': df.v2_V.values, 'v3 V': V3['V'], 'stu_V': df.stu_V.values, 'nrc_V_mean': df.nrc_V_mean.values,
            'nrcV_q10_from_glove': pre.nrcV_q10_from_glove.values, '-extneg_from_glove_tfw': -pre.extneg_from_glove_tfw.values},
      'A': {'v2_A': df.v2_A.values, 'v3 A': V3['A'], 'v3 A (native tok)': v3(tokn)['A'], 'stu_A': df.stu_A.values,
            'tok_pexcl_sum': tokb.tok_pexcl_sum.values, 'quest_all_enview': pre.quest_all_enview.values,
            'nrc_A_mean': df.nrc_A_mean.values, 'nrcA_q90_from_glove': pre.nrcA_q90_from_glove.values}}
pairs = {'V': [], 'A': []}
for t in 'VA':
    for k, s in LF[t].items():
        s = np.where(np.isfinite(s), s, np.nanmedian(s))
        rm = np.corrcoef(s[MAN], df[t].values[MAN])[0, 1]; spm = spearmanr(s[MAN], df[t].values[MAN])[0]
        z = zeroshot(s[~MAN], df[~MAN].reset_index(drop=True), t, ns=(200,))
        pairs[t].append((rm, z['ccc']))
        log(f'{k:34s} {t:2s} {rm:8.3f} {spm:9.3f} | {z["ccc"]:8.3f} {z["ccc_gauss"]:6.3f}')
for t in 'VA':
    a = np.array(pairs[t]); log(f'agreement across these scores ({t}): Pearson {np.corrcoef(a[:, 0], a[:, 1])[0, 1]:.3f}, '
                              f'Spearman {spearmanr(a[:, 0], a[:, 1])[0]:.3f}')

# ---------------------------------------------------------------- 2/3. supervised probes
_PREP = {}
def prepc(X):
    """prep() (quantile-normal + scale fitted on pool rows, label-free) cached per feature matrix."""
    k = id(X)
    if k not in _PREP: _PREP[k] = (X, prep(X, df))
    return _PREP[k][1]
def lgbm():
    class M:
        def fit(self, X, y):
            self.m = lgb.train(dict(objective='regression', learning_rate=0.03, num_leaves=7, min_data_in_leaf=15,
                                    feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10,
                                    verbose=-1, num_threads=8), lgb.Dataset(X, y), 300)
            return self
        def predict(self, X): return self.m.predict(X)
    return M()

def lab_transform(y, how):
    if how == 'raw': return y
    return ndtri((rankdata(y) - 0.5) / len(y))   # rank-normal

NSM = (100, 200, 400, 622)
def mdraws(n, k=DRAWS):
    idx = np.flatnonzero(MAN)
    if n >= len(idx): return [idx]
    return [np.random.default_rng(7000 + 1000 * n + s).choice(idx, n, replace=False) for s in range(k)]

def run(X, src='manual', model=None, how='raw', ns=NSM):
    """Train on manual (or proxy pool) labels, score on the mock. Returns {(t, n): (lin, gauss, manual-shape)}."""
    Xp = prepc(X)
    te = np.flatnonzero(TE)
    out = {}
    for t in 'VA':
        yr = df[t + 'r'].values[te]; y = df[t].values
        for n in ns:
            dr = mdraws(n) if src == 'manual' else draws(df, min(n, 14000))
            r = []
            for idx in dr:
                m = (model() if model else RidgeCV(alphas=ALPHAS)).fit(Xp[idx], lab_transform(y[idx], how))
                p = m.predict(Xp[te])
                r.append((ccc(known(p, t), yr), ccc(known(ndtri((rankdata(p) - .5) / len(p)), t), yr),
                          ccc(shaped(p, y[idx], t), yr)))
            out[(t, n)] = tuple(np.mean(r, 0))
    return out

def cv_manual(X, t, model=None, how='raw', k=10):
    """10-fold CV Pearson against the manual labels themselves (all 622)."""
    Xp = prepc(X)[MAN]; y = df[t].values[MAN]; p = np.zeros(len(y))
    for a, b in KFold(k, shuffle=True, random_state=0).split(Xp):
        p[b] = (model() if model else RidgeCV(alphas=ALPHAS)).fit(Xp[a], lab_transform(y[a], how)).predict(Xp[b])
    return np.corrcoef(p, y)[0, 1]

def fmt(name, o, ns=NSM, cv=None):
    s = f'{name:44s}'
    for t in 'VA':
        s += f' {t}[' + ' '.join(f'{o[(t, n)][0]:.3f}' for n in ns) + ']'
    s += '  @all: gauss V %.3f A %.3f, manual-shape V %.3f A %.3f' % (o[('V', ns[-1])][1], o[('A', ns[-1])][1], o[('V', ns[-1])][2], o[('A', ns[-1])][2])
    if cv: s += f'  | 10-fold r vs manual V {cv[0]:.3f} A {cv[1]:.3f}'
    return s

LOWD = np.c_[df[V2S].values, tokb[TOKZ].values, pre[[c for c in PT if 'notfw' not in c]].values]
SETS = [('raw214', df[PROV].values),
        ('baseline (raw214+tfidf128+v2 ind.)', base),
        ('low-dim label-free components (29)', LOWD),
        ('v3 composite + v2 scores (4)', np.c_[V3['V'], V3['A'], df.v2_V.values, df.v2_A.values]),
        ('baseline + pretext', np.c_[base, pre[PT].values]),
        ('baseline + tok', np.c_[base, tokb[TM].values]),
        ('baseline + tok + pretext', np.c_[base, tokb[TM].values, pre[PT].values]),
        ('baseline + native tok + pretext', np.c_[base, tokn[TM].values, pre[PT].values])]
if tab is not None:
    SC = tab[[c for c in tab.columns if c.startswith(('scarf64_', 'ae32_'))]].values
    SETS.append(('baseline + tok + pretext + scarf64 + ae32', np.c_[base, tokb[TM].values, pre[PT].values, SC]))

SKIP = os.environ.get('POST_ONLY') is not None
if SKIP: SETS_RUN = []
else: SETS_RUN = SETS
log('\n== 2. ridge trained on MANUAL labels; known-moment CCC on the rescaled mock, n = ' + str(NSM) +
    ' (10 draws below 622); linear output unless noted')
R2 = {}
for name, X in SETS_RUN:
    o = run(X); R2[name] = o
    log(fmt(name, o, cv=(cv_manual(X, 'V'), cv_manual(X, 'A'))))
log('-- label transform: rank-normal manual labels')
for name, X in ([] if SKIP else SETS[1:2] + SETS[5:7]):
    log(fmt(name + ' [rank-normal y]', run(X, how='rank')))
log('-- LightGBM (7 leaves, 300 rounds, lr 0.03) on manual labels')
for name, X in ([] if SKIP else [SETS[1], SETS[6]] + ([SETS[-1]] if tab is not None else [])):
    log(fmt('LGBM ' + name, run(X, model=lgbm), cv=(cv_manual(X, 'V', lgbm), cv_manual(X, 'A', lgbm))))

log('\n== 3. same ridge trained on proxy POOL labels at the same n (label-source gap; proxy labels match the mock by construction)')
for name, X in ([] if SKIP else [SETS[1], SETS[2], SETS[6]]):
    log(fmt('proxy-pool ' + name, run(X, src='pool')))

# ---------------------------------------------------------------- 4. post-training uses
log('\n== 4. post-training uses of the manual labels (on top of label-free / supervised predictions)')
Xb = prepc(SETS[6][1])
te = np.flatnonzero(TE); mi = np.flatnonzero(MAN)
def oof_manual(X, t, k=10):
    y = df[t].values[mi]; p = np.zeros(len(mi))
    for a, b in KFold(k, shuffle=True, random_state=1).split(mi):
        p[b] = RidgeCV(alphas=ALPHAS).fit(X[mi[a]], y[a]).predict(X[mi[b]])
    return p
def oof_manual_m(X, t, model, k=10):
    y = df[t].values[mi]; p = np.zeros(len(mi))
    for a, b in KFold(k, shuffle=True, random_state=1).split(mi):
        p[b] = model().fit(X[mi[a]], y[a]).predict(X[mi[b]])
    return p
zs = lambda x, ref_idx: (x - x[ref_idx].mean()) / x[ref_idx].std()
for t in 'VA':
    yr = df[t + 'r'].values[te]; ym = df[t].values[mi]; srm = df.source.values[mi]; srt = df.source.values[te]
    lf = V3[t]
    rid = RidgeCV(alphas=ALPHAS).fit(Xb[mi], ym).predict(Xb); rid_oof = oof_manual(Xb, t)
    gbm = lgbm().fit(Xb[mi], ym).predict(Xb); gbm_oof = oof_manual_m(Xb, t, lgbm)
    # (a) blend weights chosen by 10-fold CV on the manual labels (grid over the simplex, step 0.1)
    comp = {'v3': (lf, lf[mi]), 'ridge': (rid, rid_oof), 'lgbm': (gbm, gbm_oof)}
    Z = {k: (zs(full, mi), (oof - oof.mean()) / oof.std()) for k, (full, oof) in comp.items()}
    best = None
    for a_ in np.linspace(0, 1, 11):
        for b_ in np.linspace(0, 1 - a_, int(round((1 - a_) * 10)) + 1):
            w = (a_, b_, 1 - a_ - b_)
            r = np.corrcoef(sum(wi * Z[k][1] for wi, k in zip(w, Z)), ym)[0, 1]
            if best is None or r > best[1]: best = (w, r)
    w = best[0]
    bl = sum(wi * Z[k][0] for wi, k in zip(w, Z))
    preds = {'v3 (label-free)': lf, 'ridge on manual': rid, 'lgbm on manual': gbm, 'blend': bl,
             'equal blend': sum(Z[k][0] for k in Z) / 3}
    log(f'{t}: blend weights v3/ridge/lgbm = {w[0]:.1f}/{w[1]:.1f}/{w[2]:.1f} (10-fold CV r on manual {best[1]:.3f}; '
        f'CV r of v3 {np.corrcoef(lf[mi], ym)[0,1]:.3f}, ridge {np.corrcoef(rid_oof, ym)[0,1]:.3f}, lgbm {np.corrcoef(gbm_oof, ym)[0,1]:.3f})')
    for nm, p in preds.items():
        # (b) per-source offsets from the manual rows: move each parliament's mean prediction (in SD units of the
        #     prediction on manual rows) to the manual labels' parliament mean (in SD units of the labels), shrunk
        #     with 50 pseudo-rows. For the supervised models the in-sample fit already matches the means, so the
        #     offsets are computed on out-of-fold predictions.
        pm = {'ridge on manual': rid_oof, 'lgbm on manual': gbm_oof}.get(nm, p[mi])
        if nm == 'blend' or nm == 'equal blend':
            ww = w if nm == 'blend' else (1/3, 1/3, 1/3)
            pm = sum(wi * Z[k][1] for wi, k in zip(ww, Z))
        zp = (pm - pm.mean()) / pm.std(); zy = (ym - ym.mean()) / ym.std()
        adj = (p - p[mi].mean()) / p[mi].std()
        offs = {}
        for s in srcs:
            ms = srm == s
            offs[s] = (zy[ms].mean() - zp[ms].mean()) * ms.sum() / (ms.sum() + 50)
            adj = np.where(df.source.values == s, adj + offs[s], adj)
        # (c) shape: isotonic map prediction -> manual label (cross-fitted predictions for supervised models)
        iso = IsotonicRegression(out_of_bounds='clip').fit(pm, ym)
        ip = iso.predict(p[te] if nm not in ('blend', 'equal blend') else p[te]) + 1e-9 * p[te]
        log(f'   {nm:16s} lin {ccc(known(p[te], t), yr):.3f} | +source offsets {ccc(known(adj[te], t), yr):.3f} '
            f'(' + ' '.join(f'{s[:3]}{offs[s]:+.2f}' for s in srcs) + ') | manual-quantile shape '
            f'{ccc(shaped(p[te], ym, t), yr):.3f} | isotonic {ccc(known(ip, t), yr):.3f} | gauss '
            f'{ccc(known(ndtri((rankdata(p[te]) - .5) / len(te)), t), yr):.3f}')
    log('   by parliament (lin): ' + '  '.join(f'{s[:6]} v3 {ccc(known(lf[te], t)[srt == s], yr[srt == s]):.3f} '
                                               f'blend {ccc(known(bl[te], t)[srt == s], yr[srt == s]):.3f}' for s in srcs))
open(OUT, 'w').write('\n'.join(lines) + '\n')
print('wrote', OUT)
