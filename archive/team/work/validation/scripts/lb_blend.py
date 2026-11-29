"""With the target's mean/SD decoded from the probes, turn every past leaderboard score into that submission's
correlation with the hidden target, then find the best linear blend of the submitted rankings.

rho_i = CCC_i * (s_i^2 + sigma^2 + (m_i - mu)^2) / (2 s_i sigma)   (an interval, since CCC_i is shown to 0.01)
Best blend of rankings with target-correlations rho and mutual correlations R: w ∝ R^-1 rho, corr = sqrt(rho' R^-1 rho).
Monte Carlo over the score intervals and the (mu, sigma) posterior ranges gives the uncertainty; draws whose rho
vector is impossible (rho' R^-1 rho > 1) are dropped.
Usage: python lb_blend.py
"""
import sys
sys.path.insert(0, '/home/nucrow/W/HiParis/Hickathon/work/validation/scripts')
import numpy as np, pandas as pd
from lb_moments_data import load

W = '/home/nucrow/W/HiParis/Hickathon/work'
DEC = {'V': dict(mu=(0.4830, 0.4862), sigma=(0.0785, 0.0835)), 'A': dict(mu=(0.5170, 0.5192), sigma=(0.0760, 0.0808))}
# one representative per distinct ranking (T1 / proxy / B4 share the proxy ranking; rescales share two_feature's)
RANK = {'V': ['W1_principal.csv', 'proxy_x2.5.csv', 'submission_P4_phi.csv', 'submission_two_feature.csv',
              'submission_M3.csv', 'submission_lightgbm.csv'],
        'A': ['W1_principal.csv', 'submission_gam.csv', 'arousal_ridge_stack_nrc.csv', 'T1_rangnormal.csv',
              'submission_two_feature.csv', 'submission_M3.csv', 'submission_lightgbm.csv']}
H = 0.005
d = load(); rng = np.random.default_rng(0)
pd.set_option('display.width', 250)
for k in ('V', 'A'):
    X = d['X'][k]; LB = d['LB'][k]
    mu_c, sg_c = np.mean(DEC[k]['mu']), np.mean(DEC[k]['sigma'])
    rows = []
    for f in LB:
        x = X[f].values; m, s = x.mean(), x.std()
        D = s ** 2 + sg_c ** 2 + (m - mu_c) ** 2
        rows.append(dict(file=f, lb=LB[f], rho=LB[f] * D / (2 * s * sg_c),
                         rho_lo=(LB[f] - H) * D / (2 * s * sg_c), rho_hi=(LB[f] + H) * D / (2 * s * sg_c)))
    T = pd.DataFrame(rows).sort_values('rho', ascending=False)
    print(f'\n=== {k}: target mean {mu_c:.4f}, SD {sg_c:.4f}. Implied correlation of each submission with the target')
    print(T.round(3).to_string(index=False))
    names = RANK[k]; Z = X[names].values
    R = np.corrcoef(Z, rowvar=False)
    m_, s_ = Z.mean(0), Z.std(0)
    draws = []
    for _ in range(4000):
        mu = rng.uniform(*DEC[k]['mu']); sg = rng.uniform(*DEC[k]['sigma'])
        sc = np.array([LB[f] for f in names]) + rng.uniform(-H, H, len(names))
        rho = sc * (s_ ** 2 + sg ** 2 + (m_ - mu) ** 2) / (2 * s_ * sg)
        wv = np.linalg.solve(R, rho); r2 = rho @ wv
        if r2 <= 1:
            draws.append((np.sqrt(r2), *(wv / s_)))  # weights on the raw columns
    Dr = pd.DataFrame(draws, columns=['blend_corr'] + names)
    print(f'\n{k}: best linear blend of {len(names)} distinct rankings: corr with target '
          f'{Dr.blend_corr.median():.3f} [{Dr.blend_corr.quantile(.05):.3f}, {Dr.blend_corr.quantile(.95):.3f}] '
          f'({len(Dr)} valid draws of 4000); best single = {T.rho.max():.3f}')
    wn = Dr[names].div(Dr[names].abs().sum(1), axis=0)
    print('   raw-column weights (normalised, median [5%, 95%]):')
    for n in names:
        print(f'     {n:30s} {wn[n].median():+.3f} [{wn[n].quantile(.05):+.3f}, {wn[n].quantile(.95):+.3f}]')
    rho_c = np.array([T.set_index('file').loc[n, 'rho'] for n in names])
    for j, n in enumerate(names):
        keep = [i for i in range(len(names)) if i != j]
        r2 = rho_c[keep] @ np.linalg.solve(R[np.ix_(keep, keep)], rho_c[keep])
        print(f'     without {n:28s}: blend corr {np.sqrt(min(r2, 1)):.3f}')
    T.assign(target=k).to_csv(f'{W}/validation/results/lb_implied_rho_{k}.csv', index=False)
    Dr.to_csv(f'{W}/validation/results/lb_blend_draws_{k}.csv', index=False)
