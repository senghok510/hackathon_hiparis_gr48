"""Robustness check of shortlisted probe pairs: does the design still pin (mu, sigma) if the leaderboard truncates
scores to 2 decimals instead of rounding them, and if we decode with the wrong assumption?

mode 'round': a shown score s means the true CCC is in [s - 0.005, s + 0.005);
mode 'trunc': a shown score s means the true CCC is in [s, s + 0.01).
For each (truth mode, decode mode) we draw truths from the prior implied by the existing scores under the truth
mode, simulate the shown probe scores, decode under the decode mode, and report the expected relative CCC loss
and the posterior spread. Also reports whether the 4 scores can tell the two modes apart.
Usage: python probe_robust.py <V|A>
"""
import sys
import numpy as np, pandas as pd

W = '/home/nucrow/W/HiParis/Hickathon/work'
k = sys.argv[1]; NT = 300
EXTRA = len(sys.argv) > 2
col = {'V': 'valence_chunks_weighted_mean', 'A': 'arousal_chunks_weighted_mean'}[k]
z0 = pd.read_csv(f'{W}/submissions/submission_two_feature.csv')[col].values
rs = pd.read_csv(f'{W}/submissions/two_feature_rescaled.csv')[col].values
EXIST = [(z0.mean(), z0.std(), {'V': 0.43, 'A': 0.23}[k]), (rs.mean(), rs.std(), {'V': 0.54, 'A': 0.60}[k])]
SHORT = {
    'V': [((0.444, 0.05), (0.584, 0.05)), ((0.454, 0.06), (0.574, 0.06)), ((0.434, 0.05), (0.594, 0.05)),
          ((0.444, 0.04), (0.584, 0.04)), ((0.56, 0.07), (0.44, 0.05)), ((0.58, 0.09), (0.44, 0.05)),
          ((0.58, 0.09), (0.56, 0.07))],
    'A': [((0.56, 0.04), (0.60, 0.10)), ((0.58, 0.08), (0.56, 0.05)), ((0.56, 0.04), (0.60, 0.08)),
          ((0.54, 0.06), (0.58, 0.11)), ((0.44, 0.05), (0.58, 0.08)), ((0.45, 0.05), (0.57, 0.05)),
          ((0.46, 0.06), (0.58, 0.08)), ((0.56, 0.08), (0.58, 0.05))],
}[k]
if EXTRA:
    SHORT = {'V': [((0.45, 0.07), (0.57, 0.07)), ((0.46, 0.07), (0.58, 0.07)), ((0.454, 0.06), (0.574, 0.06)),
                   ((0.46, 0.06), (0.58, 0.08)), ((0.45, 0.06), (0.57, 0.08)), ((0.44, 0.06), (0.58, 0.06))],
             'A': [((0.46, 0.06), (0.58, 0.08)), ((0.46, 0.07), (0.58, 0.07)), ((0.45, 0.06), (0.59, 0.06)),
                   ((0.47, 0.06), (0.59, 0.08)), ((0.45, 0.07), (0.57, 0.07)), ((0.44, 0.06), (0.58, 0.08))]}[k]
mu_g = np.arange(0.38, 0.66, 0.0005); sg_g = np.arange(0.02, 0.16, 0.0005)
MU0, SG0 = [a.ravel() for a in np.meshgrid(mu_g, sg_g, indexing='ij')]


def interval(score, mode):
    return (score - 0.005, score + 0.005) if mode == 'round' else (score, score + 0.01)


def rho_iv(m, s, score, mode, MU, SG):
    a, b = interval(score, mode); D = s ** 2 + SG ** 2 + (m - MU) ** 2
    return a * D / (2 * s * SG), b * D / (2 * s * SG)


def prior(mode):
    lo = np.full(MU0.shape, 1e-6); hi = np.ones(MU0.shape)
    for m, s, sc in EXIST:
        a, b = rho_iv(m, s, sc, mode, MU0, SG0); lo = np.maximum(lo, a); hi = np.minimum(hi, b)
    ok = hi > lo
    return MU0[ok], SG0[ok], lo[ok], hi[ok]


def show(x, mode):
    return np.round(x, 2) if mode == 'round' else np.floor(x * 100 + 1e-9) / 100


def run(design, tmode, dmode, seed=0):
    MUt, SGt, LOt, HIt = prior(tmode)
    MUd, SGd, LOd, HId = prior(dmode)
    rng = np.random.default_rng(seed); w = HIt - LOt
    ti = rng.choice(len(MUt), NT, p=w / w.sum())
    tm, ts = MUt[ti], SGt[ti]; tr = LOt[ti] + rng.random(NT) * (HIt[ti] - LOt[ti])
    loss, sdm, sds, empty = [], [], [], 0
    shown = [show(2 * tr * ts * s / (s ** 2 + ts ** 2 + (m - tm) ** 2), tmode) for m, s in design]
    for t in range(NT):
        l, h = LOd.copy(), HId.copy()
        for j, (m, s) in enumerate(design):
            a, b = rho_iv(m, s, shown[j][t], dmode, MUd, SGd); l = np.maximum(l, a); h = np.minimum(h, b)
        wt = np.clip(h - l, 0, None)
        if wt.sum() == 0:
            empty += 1; wt = (HId - LOd)  # inconsistent data under this decoding: flags a wrong assumption
        wt = wt / wt.sum(); mh, sh = wt @ MUd, wt @ SGd
        loss.append(1 - 2 * sh * ts[t] / (sh ** 2 + ts[t] ** 2 + (mh - tm[t]) ** 2))
        sdm.append(np.sqrt(wt @ (MUd - mh) ** 2)); sds.append(np.sqrt(wt @ (SGd - sh) ** 2))
    return np.mean(loss) * 100, np.percentile(loss, 90) * 100, np.mean(sdm), np.mean(sds), empty / NT, \
        [(np.percentile(x, 5), np.percentile(x, 95)) for x in shown]


rows = []
for d in SHORT:
    r = {'probe1': d[0], 'probe2': d[1]}
    for tm_, dm_ in (('round', 'round'), ('trunc', 'trunc'), ('trunc', 'round'), ('round', 'trunc')):
        L, L90, sm, ss, emp, rng_ = run(d, tm_, dm_)
        r[f'{tm_[0]}{dm_[0]}_loss%'] = round(L, 3); r[f'{tm_[0]}{dm_[0]}_p90%'] = round(L90, 3)
        if tm_ == dm_ == 'round':
            r['sd_mu'] = round(sm, 4); r['sd_sigma'] = round(ss, 4)
            r['score_range_p1'] = tuple(np.round(rng_[0], 2)); r['score_range_p2'] = tuple(np.round(rng_[1], 2))
        if tm_ != dm_:
            r[f'{tm_[0]}{dm_[0]}_flagged'] = round(emp, 2)
    rows.append(r); print(r, flush=True)
pd.set_option('display.width', 300)
R = pd.DataFrame(rows); print(R.to_string(index=False))
R.to_csv(f'{W}/validation/results/probe_robust_{k}{"_extra" if EXTRA else ""}.csv', index=False)
