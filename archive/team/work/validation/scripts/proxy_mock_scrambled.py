"""What does Lin's CCC give if a submission keeps its mean and SD but loses its ordering?

Scored against the 1% proxy test mock (3,728 rows), rescaled to the decoded target moments
(V mean 0.4847 / SD 0.0811, A mean 0.5181 / SD 0.0788), for every submission column with nonzero spread:
  original  the submission as submitted
  inverted  every value flipped around the submission's own mean: x' = 2*mean(x) - x (same mean and SD)
  random    every value replaced by a draw from Normal(mean(x), sd(x)) (only the 4 moments kept); 50 draws
Moments are taken over the full test file (372,812 rows), as the leaderboard sees it.
Usage: python proxy_mock_scrambled.py
"""
import sys
sys.path.insert(0, '/home/nucrow/W/HiParis/Hickathon/work/validation/scripts')
import numpy as np, pandas as pd
from lb_moments_data import load

W = '/home/nucrow/W/HiParis/Hickathon/work'
TARGET = {'V': (0.4847, 0.0811), 'A': (0.5181, 0.0788)}
COL = {'V': 'valence_chunks_weighted_mean', 'A': 'arousal_chunks_weighted_mean'}
NDRAW = 50


def ccc(x, y):
    return 2 * np.mean((x - x.mean()) * (y - y.mean())) / (x.var() + y.var() + (x.mean() - y.mean()) ** 2)


d = load(); pos = d['pos']; rng = np.random.default_rng(0)
rows = []
for k in ('V', 'A'):
    J = d['mock'][COL[k]].values
    mu, sg = TARGET[k]; Jr = mu + sg * (J - J.mean()) / J.std()
    for f in d['X'][k].columns:
        x = d['X'][k][f].values
        m, s = x.mean(), x.std()
        if s == 0:
            continue
        inv = 2 * m - x
        rnd = [ccc(rng.normal(m, s, len(x))[pos], Jr) for _ in range(NDRAW)]
        rows.append(dict(target=k, file=f, leaderboard=d['LB'][k].get(f, np.nan), mean=m, sd=s,
                         original=ccc(x[pos], Jr), inverted=ccc(inv[pos], Jr),
                         random_mean=np.mean(rnd), random_lo=np.percentile(rnd, 5), random_hi=np.percentile(rnd, 95),
                         ceiling_if_perfect=2 * s * sg / (s ** 2 + sg ** 2 + (m - mu) ** 2)))
R = pd.DataFrame(rows)
pd.set_option('display.width', 250)
for k in ('V', 'A'):
    S = R[R.target == k].sort_values('original', ascending=False)
    print(f'\n=== {k}: mock rescaled to mean {TARGET[k][0]} / SD {TARGET[k][1]}  (n={len(pos)} rows, {NDRAW} random draws)')
    print(S.drop(columns='target').round(3).to_string(index=False))
R.to_csv(f'{W}/validation/results/proxy_mock_scrambled.csv', index=False)
