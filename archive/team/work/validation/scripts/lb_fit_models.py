"""Fit 'y = basis-combination of proxy quantities + independent noise' models to the leaderboard CCC scores, with a
bootstrap for uncertainty (resample the 3,728 proxy-mock test rows, jitter every score uniformly within its 0.01
rounding interval, refit).

For y = sum_j w_j B_j + e with e independent of all submissions, cov(x_i, y) = sum_j w_j cov(x_i, B_j), so each score
CCC_i = 2 cov(x_i, y) / (s_i^2 + sigma^2 + (m_i - mu)^2) depends only on (w, mu, sigma).
Usage: python lb_fit_models.py
"""
import sys, warnings
sys.path.insert(0, '/home/nucrow/W/HiParis/Hickathon/work/validation/scripts')
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from lb_moments_data import load  # noqa: E402
warnings.filterwarnings('ignore')

H = 0.005
data = load()


def fit(k, bases, lbv, pos_idx, n_starts=6):
    X, scored, J = data['X'][k], data['scored'][k], data['mockvals']
    Xs = X[scored].values
    m, s2 = Xs.mean(0), Xs.var(0)
    xs = Xs[data['pos'][pos_idx]]
    B = np.column_stack([bases[b][pos_idx] for b in bases])
    C = np.array([[np.cov(xs[:, i], B[:, j])[0, 1] for j in range(B.shape[1])] for i in range(xs.shape[1])])
    nb = B.shape[1]

    def res(p):
        w, mu, sg = p[:nb], p[nb], p[nb + 1]
        return (2 * C @ w / (s2 + sg ** 2 + (m - mu) ** 2) - lbv) / H
    best = None
    for mu0 in (0.3, 0.45, 0.6):
        for sg0 in (0.05, 0.1, 0.2):
            r = least_squares(res, np.r_[np.full(nb, 0.2), mu0, sg0],
                              bounds=(np.r_[np.full(nb, -5), -1, 0.005], np.r_[np.full(nb, 5), 2, 1]))
            if best is None or r.cost < best.cost:
                best = r
    w, mu, sg = best.x[:nb], best.x[nb], best.x[nb + 1]
    Bc = B - B.mean(0)
    sd_signal = np.sqrt(np.var(Bc @ w))
    return dict(mu=mu, sigma=sg, r_signal=sd_signal / sg, rms=np.sqrt(np.mean((best.fun * H) ** 2)),
                max_abs=np.max(np.abs(best.fun * H)), w=w, pred=lbv + best.fun * H)


mock = data['mock']
JV, JA = mock.valence_chunks_weighted_mean.values, mock.arousal_chunks_weighted_mean.values
MODELS = {
    'V': {'proxy_V': {'JV': JV}, 'proxy_V + proxy_A': {'JV': JV, 'JA': JA}},
    'A': {'proxy_A': {'JA': JA}, 'proxy_A + proxy_V': {'JA': JA, 'JV': JV},
          'proxy_A + |proxy_V-.5|': {'JA': JA, 'ext': np.abs(JV - 0.5)},
          'proxy_V only': {'JV': JV}, '|proxy_V-.5| only': {'ext': np.abs(JV - 0.5)}},
}
rng = np.random.default_rng(0)
n = len(mock); rows = []
for k, models in MODELS.items():
    lb = np.array([data['LB'][k][f] for f in data['scored'][k]])
    for name, bases in models.items():
        base = fit(k, bases, lb, np.arange(n))
        boots = []
        for b in range(200):
            idx = rng.integers(0, n, n)
            boots.append(fit(k, bases, lb + rng.uniform(-H, H, len(lb)), idx))
        Bt = pd.DataFrame(boots)
        q = lambda c: f'{base[c]:.3f} [{Bt[c].quantile(.05):.3f}, {Bt[c].quantile(.95):.3f}]'
        rows.append(dict(target=k, model=name, n_scores=len(lb), rms_resid=round(base['rms'], 4), max_resid=round(base['max_abs'], 3),
                         mu=q('mu'), sigma=q('sigma'), corr_y_signal=q('r_signal'), weights=np.round(base['w'], 3)))
        print(k, name, 'pred:', dict(zip(data['scored'][k], np.round(base['pred'], 3))), flush=True)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60)
R = pd.DataFrame(rows)
print(R.to_string(index=False))
R.to_csv('/home/nucrow/W/HiParis/Hickathon/work/validation/results/lb_model_fits.csv', index=False)
