"""How well does the proxy validation reproduce the real leaderboard?

The 1% mock (3,728 test rows) is affinely rescaled to the target moments decoded from the probes
(V mean 0.4847 / SD 0.0811, A mean 0.5181 / SD 0.0788). Every submission, as submitted (not rescaled), is scored
with Lin's CCC on those rows and compared with its real leaderboard score. A bootstrap over the 3,728 rows gives
the sampling noise of the mock score.
Usage: python proxy_mock_vs_lb.py
"""
import sys
sys.path.insert(0, '/home/nucrow/W/HiParis/Hickathon/work/validation/scripts')
import numpy as np, pandas as pd
from lb_moments_data import load

W = '/home/nucrow/W/HiParis/Hickathon/work'
TARGET = {'V': (0.4847, 0.0811), 'A': (0.5181, 0.0788)}
COL = {'V': 'valence_chunks_weighted_mean', 'A': 'arousal_chunks_weighted_mean'}


def ccc(x, y):
    return 2 * np.mean((x - x.mean()) * (y - y.mean())) / (x.var() + y.var() + (x.mean() - y.mean()) ** 2)


d = load(); pos = d['pos']; rng = np.random.default_rng(0)
boot = [rng.integers(0, len(pos), len(pos)) for _ in range(500)]
rows = []
for k in ('V', 'A'):
    J = d['mock'][COL[k]].values
    mu, sg = TARGET[k]
    Jr = mu + sg * (J - J.mean()) / J.std()
    for f, lb in d['LB'][k].items():
        x = d['X'][k][f].values[pos]
        b = [ccc(x[i], Jr[i]) for i in boot]
        rows.append(dict(target=k, file=f, leaderboard=lb, proxy_mock_ccc=ccc(x, Jr),
                         mock_lo=np.percentile(b, 5), mock_hi=np.percentile(b, 95), sub_mean=x.mean(), sub_sd=x.std()))
R = pd.DataFrame(rows); R['diff'] = R.proxy_mock_ccc - R.leaderboard
pd.set_option('display.width', 250)
for k in ('V', 'A'):
    S = R[R.target == k].sort_values('leaderboard', ascending=False)
    print(f'\n=== {k}: mock rescaled to mean {TARGET[k][0]} / SD {TARGET[k][1]}')
    print(S.drop(columns='target').round(3).to_string(index=False))
    print(f'   MAE {S["diff"].abs().mean():.3f}, mean diff {S["diff"].mean():+.3f}, '
          f'Pearson {S.leaderboard.corr(S.proxy_mock_ccc):.3f}, Spearman {S.leaderboard.corr(S.proxy_mock_ccc, method="spearman"):.3f}, '
          f'LB inside mock 90% band: {((S.leaderboard >= S.mock_lo - 0.005) & (S.leaderboard <= S.mock_hi + 0.005)).sum()}/{len(S)}')
R.to_csv(f'{W}/validation/results/proxy_mock_vs_lb.csv', index=False)
