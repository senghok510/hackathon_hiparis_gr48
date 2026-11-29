"""Compare the v2 label-free scorer with the old E2 pipeline on the proxy-labelled training rows.

proxy labels are used ONLY to score here. The v2 students never saw these texts; the old E2 students saw the 10k
texts (not the 5k), so the 5k column is the fair E2 comparison.
Usage: python validation/scripts/v2_eval.py  (prints a table; also writes validation/results/v2_eval.txt)
"""
import os, sys, io, contextlib
W = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, W)
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
from scipy.special import ndtri
import v2

rz = lambda x: ndtri((rankdata(x) - 0.5) / len(x))


def ccc(p, y):
    p, y = np.asarray(p, float), np.asarray(y, float)
    return 2 * np.cov(p, y, bias=True)[0, 1] / (p.var() + y.var() + (p.mean() - y.mean()) ** 2)


def oracle(score, y):   # ranks mapped onto the label distribution itself: the best any calibration can do
    return np.quantile(y, (rankdata(score) - 0.5) / len(score))


def main():
    L = pd.concat([pd.read_parquet(f'{W}/validation/val10k_feats.parquet').assign(part='10k'),
                   pd.read_parquet(f'{W}/validation/val5k_feats.parquet').assign(part='5k')])
    L = L.drop_duplicates('id').dropna(subset=['V_proxy', 'A_proxy']).reset_index(drop=True)
    L = L.merge(pd.read_parquet(f'{W}/cache/train_feats.parquet', columns=['id', 'U1_V', 'U1_A']), on='id', how='left')
    old = L[['stu_V', 'stu_A', 's6_excl']].rename(columns=lambda c: 'old_' + c)
    A = v2.load()
    D = pd.concat([v2.add_indicators(L.drop(columns=['stu_V', 'stu_A', 's6_excl']), A), old], axis=1)

    # old E2, exactly as the old predict.py combined it (ranks taken within the scored set)
    proc, calm = D.r_proc_short.values > 0, (D.r_proc_short.values > 0) | (D.r_verdict.values > 0)
    e2V = np.where(proc, 0.0, np.mean([rz(D.U1_V.fillna(0)), rz(D.w2v_V.fillna(D.w2v_V.median())),
                                       rz(D.old_stu_V.fillna(0))], axis=0))
    e2A = np.mean([rz(D.U1_A.fillna(0)), rz(D.old_stu_A.fillna(0)), rz(D.old_s6_excl.fillna(0))], axis=0)
    e2A = np.where(calm, np.quantile(e2A, 0.10), e2A)

    variants = {'V': {'E2 (old pipeline)': None,
                      'v2 families only': dict(V_extra={}),
                      'v2 + student': dict(V_extra={'stu_V': 1}),
                      'v2 + student + w2v  [default]': {},
                      'v2 default, no procedural-neutral rule': dict(V_proc_neutral=False)},
                'A': {'E2 (old pipeline)': None,
                      'v2 families only': dict(A_extra={}, A_pin_calm=False),
                      'v2 + students': dict(A_extra={'stu_A': 1, 's6_excl': 1}),
                      'v2 + students + native comp (within-language)': dict(A_extra={'stu_A': 1, 's6_excl': 1, 'nproc_lang': 1}),
                      'v2 + students + native comp (aligned)  [default]': {},
                      'v2 default, no calm pin': dict(A_pin_calm=False)}}
    lines = []
    srcs = sorted(D.source.unique())
    for k, (m0, s0) in v2.DEFAULT_SCALE.items():
        y = D[f'{k}_proxy'].values
        lines.append(f'\n== {"Valence" if k == "V" else "Arousal"}  (n={len(D)}, of which 5k held out from old students: '
                     f'{(D.part == "5k").sum()})')
        lines.append(f'{"variant":52s} {"Sp all":>7s} {"Sp 5k":>6s} ' + ' '.join(f'{s[:6]:>7s}' for s in srcs)
                     + f' {"CCC hedge":>9s} {"CCC PROXYsc":>9s} {"CCC orcl":>8s}')
        for name, cfg in variants[k].items():
            if cfg is None:
                sc = e2V if k == 'V' else e2A
                hedge = m0 + s0 * rz(sc); jsc = y.mean() + y.std() * rz(sc)
            else:
                S = v2.Scorer(A, cfg)
                sc = S.raw_scores(D)[k]
                hedge = S.predict(D)[k]
                jsc = S.predict(D, {k: (y.mean(), y.std())})[k]
            h5 = (D.part == '5k').values
            per = ' '.join(f'{spearmanr(sc[D.source == s], y[D.source == s])[0]:7.3f}' for s in srcs)
            lines.append(f'{name:52s} {spearmanr(sc, y)[0]:7.3f} {spearmanr(sc[h5], y[h5])[0]:6.3f} {per} '
                         f'{ccc(hedge, y):9.3f} {ccc(jsc, y):9.3f} {ccc(oracle(sc, y), y):8.3f}')
    lines.append('\nCCC hedge = default label-free scale (V mean 0.49 sd 0.12, A mean 0.46 sd 0.15); CCC PROXYsc = same '
                 'ranking at proxy\'s mean/sd (normal shape); CCC orcl = ranks mapped onto the proxy distribution itself.')
    txt = '\n'.join(lines)
    print(txt)
    open(f'{W}/validation/results/v2_eval.txt', 'w').write(txt + '\n')


if __name__ == '__main__':
    main()
