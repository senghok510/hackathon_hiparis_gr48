"""Evaluate pretext outputs: zero-shot (single predicted target as V/A), probes on predictions / latents, and ALL+extra."""
import sys; sys.path.insert(0, '/workspace/va/scripts')
from common import *
fe = load_feats(); ids = fe.id.values; e = eval_set()
pos = pd.Series(np.arange(len(ids)), index=ids)
ALL = np.load(f'{ROOT}/feat/X_rankgauss.npy').astype(np.float32)  # rank-gauss ALL (stronger base)
ZS = {'nrc_from_sem': ('nrc_V_mean', 'nrc_A_mean'), 'nrc_from_glove': ('nrc_V_mean', 'nrc_A_mean'),
      'excl_from_content_fr': (None, 'exclamation_present'), 'excl_from_content_all': (None, 'exclamation_present'),
      'ques_from_content': (None, 'question_present'), 'cross_from_sem': ('nrc_V_mean', 'exclamation_present'),
      'punct_from_content': (None, 'exclamation_present'), 'nrc_from_nonlex': ('nrc_V_mean', 'nrc_A_mean'), 'excl_from_nonlex_fr': (None, 'exclamation_present')}
for name in sys.argv[1:]:
    z = np.load(f'{ROOT}/feat/pt_{name}.npz')
    name0 = name.replace('_v2', ''); P, Z, cols = z['P'], z['Z'].astype(np.float32), list(z['cols'])
    sids = z['ids']; spos = pos[sids].values
    assert (sids == ids[spos]).all()
    # univariate: best predicted columns vs proxy
    ei = pd.Series(np.arange(len(sids)), index=sids)[e.id].values
    rv = [abs(np.corrcoef(P[ei, j], e.V)[0, 1]) for j in range(P.shape[1])]
    ra = [abs(np.corrcoef(P[ei, j], e.A)[0, 1]) for j in range(P.shape[1])]
    print(f'[{name}] best single predicted col vs proxy: V {cols[int(np.argmax(rv))]} |r|={max(rv):.3f}; A {cols[int(np.argmax(ra))]} |r|={max(ra):.3f}')
    zv, za = ZS.get(name0, (None, None))
    if zv or za:
        pv = P[:, cols.index(zv)] if zv else fe.nrc_V_mean.values[spos]
        pa = P[:, cols.index(za)] if za else fe.nrc_A_mean.values[spos]
        score(sids, pv, pa, f'zeroshot pretext {name}: {zv or "raw nrc_V_mean"} / {za}')
    probe_manual(P, sids, f'ridge-manual pretext preds {name}')
    probe_manual(Z, sids, f'ridge-manual pretext latent {name}')
    probe_proxy(Z, sids, f'ridge pretext latent {name}')
    probe_manual(np.hstack([ALL[spos], P]), sids, f'ridge-manual ALLrg + pretext preds {name}')
    probe_manual(np.hstack([ALL[spos], Z]), sids, f'ridge-manual ALLrg + pretext latent {name}')
