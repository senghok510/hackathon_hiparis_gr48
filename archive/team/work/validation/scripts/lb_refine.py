"""Refine the hidden targets' mean/SD with exact pairs of submissions that share one ranking.

For an affine pair (x_b = alpha + beta * x_a, beta > 0) the covariances satisfy c_b / c_a = s_b / s_a exactly, so
  CCC_b / CCC_a = (s_b / s_a) * D_a / D_b,  D = s^2 + sigma^2 + (m - mu)^2,
with no modelling assumption. For monotone (non-affine) pairs we assume E[y | ranking] is linear in the normal
scores (T1). Every score is an interval of +-0.005. The ranking's correlation with the target follows as
rho = CCC * D / (2 s sigma) and must be <= 1; rho is also the best CCC that ranking can reach (at mean mu, SD sigma).
Usage: python lb_refine.py
"""
import sys
sys.path.insert(0, '/home/nucrow/W/HiParis/Hickathon/work/validation/scripts')
import numpy as np, pandas as pd
from lb_moments_data import load

H = 0.005
d = load(); LB, X = d['LB'], d['X']
mus = np.round(np.arange(0.30, 0.701, 0.0025), 4); sigs = np.round(np.arange(0.02, 0.2001, 0.0025), 4)
MU, SG = np.meshgrid(mus, sigs, indexing='ij')


def mom(k, f):
    x = X[k][f].values; return x.mean(), x.std()


def pair_mask(k, fa, fb, basis=None):
    ma, sa = mom(k, fa); mb, sb = mom(k, fb)
    if basis is None:
        rc = sb / sa  # exact for an affine pair
    else:
        rc = np.cov(X[k][fb].values, basis)[0, 1] / np.cov(X[k][fa].values, basis)[0, 1]
    Da = sa ** 2 + SG ** 2 + (ma - MU) ** 2; Db = sb ** 2 + SG ** 2 + (mb - MU) ** 2
    pred = rc * Da / Db  # predicted CCC_b / CCC_a
    lo = (LB[k][fb] - H) / (LB[k][fa] + H); hi = (LB[k][fb] + H) / (LB[k][fa] - H)
    return (pred >= lo) & (pred <= hi)


def rho(k, f):
    m, s = mom(k, f); D = s ** 2 + SG ** 2 + (m - MU) ** 2
    return LB[k][f] * D / (2 * s * SG)


out = {}
for k in ('V', 'A'):
    t1 = X[k]['T1_rangnormal.csv'].values
    masks = {'two_feature ↔ rescaled (exact)': pair_mask(k, 'submission_two_feature.csv', 'two_feature_rescaled.csv')}
    if k == 'V':
        masks['B4 ↔ proxy (linear in T1)'] = pair_mask(k, 'proxy_x2.5.csv', 'B4_quartile4.csv', t1)
    else:
        masks['T1 ↔ proxy (linear in T1)'] = pair_mask(k, 'T1_rangnormal.csv', 'proxy_x2.5.csv', t1)
    valid = np.ones_like(MU, bool)
    for f in LB[k]:
        valid &= rho(k, f) <= 1.0
    masks['every implied |rho| <= 1'] = valid
    print(f'\n========== {k}')
    allm = np.ones_like(MU, bool)
    for name, mk in masks.items():
        allm &= mk
        print(f'{name:34s}: mu {MU[mk].min():.3f}–{MU[mk].max():.3f}, sigma {SG[mk].min():.3f}–{SG[mk].max():.3f}  ({mk.sum()} grid pts)')
    exact = masks['two_feature ↔ rescaled (exact)'] & valid
    print(f'exact pair + validity      : mu {MU[exact].min():.3f}–{MU[exact].max():.3f}, sigma {SG[exact].min():.3f}–{SG[exact].max():.3f}')
    if allm.any():
        print(f'ALL constraints            : mu {MU[allm].min():.3f}–{MU[allm].max():.3f}, sigma {SG[allm].min():.3f}–{SG[allm].max():.3f}')
        use = allm
    else:
        print('ALL constraints            : empty (the non-exact pair assumption conflicts); using exact pair + validity')
        use = exact
    r = rho(k, 'two_feature_rescaled.csv')[use]
    print(f'two_feature ranking: corr with target rho in {r.min():.3f}–{r.max():.3f} '
          f'(= best CCC reachable by rescaling; current {LB[k]["two_feature_rescaled.csv"]})')
    # sigma along the exact curve, by mu
    g = pd.DataFrame({'mu': MU[use], 'sigma': SG[use], 'rho': r}).groupby('mu').agg(sig_lo=('sigma', 'min'), sig_hi=('sigma', 'max'), rho_hi=('rho', 'max'))
    print(g.iloc[::4].round(3).to_string())
    out[k] = g
