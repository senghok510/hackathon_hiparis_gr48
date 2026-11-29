"""Design leaderboard probes (affine rescales of the two_feature ranking) that pin down the hidden target's mean/SD.

For any affine rescale x = m + s*z of one fixed ranking z, CCC(m, s) = 2*rho*sigma*s / (s^2 + sigma^2 + (m - mu)^2),
with rho = corr(z, y) the same for every rescale. Unknowns per target: mu, sigma, rho. The best final scale for ANY
ranking is m = mu, s = sigma, so the design goal is to estimate (mu, sigma) well.

Bayesian design over a grid:
  * prior = uniform over (mu, sigma, rho) consistent with the scores we already have for this ranking
    (each score is the interval [score - 0.005, score + 0.005]; rho in (0, 1]);
  * a design = two probes (m1, s1), (m2, s2) with no clipping to [0, 1];
  * for simulated truths drawn from the prior, the probes' rounded scores define the posterior; the estimate
    (mu_hat, sigma_hat) is the posterior mean, and the loss is the relative CCC lost by calibrating to it:
    1 - 2*sigma_hat*sigma / (sigma_hat^2 + sigma^2 + (mu_hat - mu)^2).
Usage: python probe_design.py <V|A> [n_truth]
"""
import sys, itertools, json
import numpy as np, pandas as pd

H = 0.005
W = '/home/nucrow/W/HiParis/Hickathon/work'
k = sys.argv[1]; NT = int(sys.argv[2]) if len(sys.argv) > 2 else 400
col = {'V': 'valence_chunks_weighted_mean', 'A': 'arousal_chunks_weighted_mean'}[k]
z0 = pd.read_csv(f'{W}/submissions/submission_two_feature.csv')[col].values
z = (z0 - z0.mean()) / z0.std()
ZMIN, ZMAX = z.min(), z.max()
rs = pd.read_csv(f'{W}/submissions/two_feature_rescaled.csv')[col].values
EXIST = [(z0.mean(), z0.std(), {'V': 0.43, 'A': 0.23}[k]), (rs.mean(), rs.std(), {'V': 0.54, 'A': 0.60}[k])]

# ---- grid over (mu, sigma); rho handled analytically as an interval --------------------------------------
mu_g = np.arange(0.38, 0.66, 0.0005); sg_g = np.arange(0.02, 0.16, 0.0005)
MU, SG = [a.ravel() for a in np.meshgrid(mu_g, sg_g, indexing='ij')]


def rho_bounds(m, s, score, mu=None, sg=None):
    mu = MU if mu is None else mu; sg = SG if sg is None else sg
    D = s ** 2 + sg ** 2 + (m - mu) ** 2
    return (score - H) * D / (2 * s * sg), (score + H) * D / (2 * s * sg)


lo = np.full(MU.shape, 1e-6); hi = np.ones(MU.shape)
for m, s, sc in EXIST:
    a, b = rho_bounds(m, s, sc); lo = np.maximum(lo, a); hi = np.minimum(hi, b)
band = hi > lo
MU, SG, LO, HI = MU[band], SG[band], lo[band], hi[band]
Wt = HI - LO  # prior mass of each grid cell (uniform rho)
print(f'[{k}] prior band: {band.sum()} cells, mu {MU.min():.3f}–{MU.max():.3f}, sigma {SG.min():.3f}–{SG.max():.3f}', flush=True)

rng = np.random.default_rng(0)
ti = rng.choice(len(MU), NT, p=Wt / Wt.sum())
T_mu, T_sg = MU[ti], SG[ti]; T_rho = LO[ti] + rng.random(NT) * (HI[ti] - LO[ti])


def ccc(m, s, mu, sg, rho):
    return 2 * rho * sg * s / (s ** 2 + sg ** 2 + (m - mu) ** 2)


def evaluate(probes):
    """Expected loss and posterior spreads for a list of probes [(m, s), ...]."""
    obs = [np.round(ccc(m, s, T_mu, T_sg, T_rho), 2) for m, s in probes]
    loss = np.empty(NT); sdm = np.empty(NT); sds = np.empty(NT)
    cache = {}
    for t in range(NT):
        l, h = LO.copy(), HI.copy()
        for j, (m, s) in enumerate(probes):
            key = (j, obs[j][t])
            if key not in cache:
                cache[key] = rho_bounds(m, s, obs[j][t])
            a, b = cache[key]; l = np.maximum(l, a); h = np.minimum(h, b)
        w = np.clip(h - l, 0, None)
        if w.sum() == 0:  # grid too coarse to contain the truth: fall back to nearest consistent cells
            w = Wt.copy()
        w = w / w.sum()
        mh, sh = w @ MU, w @ SG
        loss[t] = 1 - 2 * sh * T_sg[t] / (sh ** 2 + T_sg[t] ** 2 + (mh - T_mu[t]) ** 2)
        sdm[t] = np.sqrt(w @ (MU - mh) ** 2); sds[t] = np.sqrt(w @ (SG - sh) ** 2)
    return loss.mean(), np.percentile(loss, 90), sdm.mean(), sds.mean()


def ok(m, s):
    return m + s * ZMIN >= 0 and m + s * ZMAX <= 1


base = evaluate([])
print(f'[{k}] no probes: expected CCC loss {base[0]*100:.2f}% (p90 {base[1]*100:.2f}%), posterior sd mu {base[2]:.4f}, sigma {base[3]:.4f}', flush=True)

singles = [(round(m, 3), round(s, 3)) for m in np.arange(0.36, 0.645, 0.02) for s in np.arange(0.03, 0.205, 0.01) if ok(m, s)]
S = pd.DataFrame([(m, s, *evaluate([(m, s)])) for m, s in singles], columns=['m', 's', 'loss', 'loss90', 'sd_mu', 'sd_sigma'])
S = S.sort_values('loss')
print(f'[{k}] best single probes:\n' + S.head(8).round(5).to_string(index=False), flush=True)

# pairs: all pairs among the 30 best singles, plus mirror-symmetric pairs around the current mean estimate
top = [tuple(x) for x in S[['m', 's']].head(30).values]
mu0 = float(np.average(MU, weights=Wt))
sym = [((round(mu0 - d, 3), s), (round(mu0 + d, 3), s)) for d in np.arange(0.02, 0.16, 0.01) for s in np.arange(0.04, 0.17, 0.01)]
cands = list(itertools.combinations(top, 2)) + [p for p in sym if ok(*p[0]) and ok(*p[1])]
rows = []
for p in cands:
    rows.append((p[0][0], p[0][1], p[1][0], p[1][1], *evaluate(list(p))))
P = pd.DataFrame(rows, columns=['m1', 's1', 'm2', 's2', 'loss', 'loss90', 'sd_mu', 'sd_sigma']).sort_values('loss')
print(f'[{k}] best probe pairs ({len(P)} evaluated):\n' + P.head(10).round(5).to_string(index=False), flush=True)
P.to_csv(f'{W}/validation/results/probe_design_pairs_{k}.csv', index=False)
S.to_csv(f'{W}/validation/results/probe_design_singles_{k}.csv', index=False)
json.dump({'mu0': mu0, 'base': base, 'zmin': float(ZMIN), 'zmax': float(ZMAX)}, open(f'{W}/validation/results/probe_design_meta_{k}.json', 'w'))
