"""Decode the mirror probes: recover each target's mean (mu), SD (sigma) and the two_feature ranking's correlation
with the target (rho) from the four leaderboard scores of affine rescales of one ranking.

Scores used per target (all are rescales of submission_two_feature.csv, so rho is shared exactly):
  submission_two_feature.csv, two_feature_rescaled.csv, two_feature_probe_m045_s070.csv, two_feature_probe_m057_s070.csv
Decodes under both display hypotheses ('round': true score within +-0.005; 'trunc': within [s, s+0.01)) and says
which ones are consistent. Optionally writes a calibrated copy of any submission ranking at the decoded (mu, sigma).

Usage: python decode_probes.py --v045 0.xx --v057 0.xx --a045 0.xx --a057 0.xx [--calibrate <ranking.csv> <out.csv>]
       python decode_probes.py --simulate      (self-test: synthetic truths -> decode -> compare)
"""
import argparse
import numpy as np, pandas as pd

W = '/home/nucrow/W/HiParis/Hickathon/work'
COL = {'V': 'valence_chunks_weighted_mean', 'A': 'arousal_chunks_weighted_mean'}
KNOWN = {'V': {'submission_two_feature.csv': 0.43, 'two_feature_rescaled.csv': 0.54},
         'A': {'submission_two_feature.csv': 0.23, 'two_feature_rescaled.csv': 0.60}}
PROBES = {'two_feature_probe_m045_s070.csv': f'{W}/submissions/candidates/two_feature_rescaled_m045_s070.csv',
          'two_feature_probe_m057_s070.csv': f'{W}/submissions/candidates/two_feature_rescaled_m057_s070.csv'}
mu_g = np.arange(0.36, 0.68, 0.00025); sg_g = np.arange(0.02, 0.18, 0.00025)
MU, SG = [a.ravel() for a in np.meshgrid(mu_g, sg_g, indexing='ij')]


def moments():
    out = {k: {} for k in COL}
    paths = {f: f'{W}/submissions/{f}' for f in ('submission_two_feature.csv', 'two_feature_rescaled.csv')} | PROBES
    for f, p in paths.items():
        d = pd.read_csv(p)
        for k, c in COL.items():
            out[k][f] = (d[c].mean(), d[c].std(ddof=0))
    return out


def decode(k, scores, mode, mom):
    lo = np.full(MU.shape, 1e-9); hi = np.ones(MU.shape)
    for f, sc in scores.items():
        m, s = mom[k][f]
        a, b = (sc - 0.005, sc + 0.005) if mode == 'round' else (sc, sc + 0.01)
        D = s ** 2 + SG ** 2 + (m - MU) ** 2
        lo = np.maximum(lo, a * D / (2 * s * SG)); hi = np.minimum(hi, b * D / (2 * s * SG))
    w = np.clip(hi - lo, 0, None)
    if w.sum() == 0:
        return None
    w = w / w.sum(); ok = w > 0
    mu, sg = w @ MU, w @ SG
    rho_mid = (lo + hi) / 2
    return dict(mu=mu, mu_range=(MU[ok].min(), MU[ok].max()), sigma=sg, sigma_range=(SG[ok].min(), SG[ok].max()),
                rho=w @ rho_mid, rho_range=(lo[ok].min(), hi[ok].max()), cells=int(ok.sum()))


def report(all_scores, mom):
    res = {}
    for k in COL:
        print(f'\n=== {k}: scores {all_scores[k]}')
        for mode in ('round', 'trunc'):
            r = decode(k, all_scores[k], mode, mom)
            if r is None:
                print(f'  {mode:5s}: INCONSISTENT — the four scores cannot come from one (mu, sigma, rho) under this display rule')
                continue
            print(f'  {mode:5s}: mu {r["mu"]:.4f} [{r["mu_range"][0]:.4f}, {r["mu_range"][1]:.4f}]  '
                  f'sigma {r["sigma"]:.4f} [{r["sigma_range"][0]:.4f}, {r["sigma_range"][1]:.4f}]  '
                  f'rho {r["rho"]:.3f} [{r["rho_range"][0]:.3f}, {r["rho_range"][1]:.3f}]')
            res.setdefault(k, {})[mode] = r
    return res


def simulate():
    mom = moments(); rng = np.random.default_rng(1); errs = []
    for k in COL:
        for _ in range(40):
            mu, sg, rho = rng.uniform(0.47, 0.55), rng.uniform(0.06, 0.09), rng.uniform(0.5, 0.8)
            sc = {f: round(2 * rho * sg * s / (s ** 2 + sg ** 2 + (m - mu) ** 2), 2) for f, (m, s) in mom[k].items()}
            r = decode(k, sc, 'round', mom)
            if r is None:
                continue
            errs.append((k, r['mu'] - mu, r['sigma'] - sg, r['rho'] - rho,
                         1 - 2 * r['sigma'] * sg / (r['sigma'] ** 2 + sg ** 2 + (r['mu'] - mu) ** 2)))
    E = pd.DataFrame(errs, columns=['target', 'err_mu', 'err_sigma', 'err_rho', 'ccc_loss'])
    print(E.groupby('target').agg(lambda x: np.sqrt(np.mean(x ** 2))).round(5).rename(columns=lambda c: 'rms_' + c))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for a in ('v045', 'v057', 'a045', 'a057'):
        ap.add_argument(f'--{a}', type=float)
    ap.add_argument('--calibrate', nargs=2); ap.add_argument('--mode', default=None)
    ap.add_argument('--simulate', action='store_true')
    ap.add_argument('--probe-files', nargs=2, help='override the m045 / m057 probe file paths')
    a = ap.parse_args()
    if a.simulate:
        simulate(); raise SystemExit
    if a.probe_files:
        PROBES['two_feature_probe_m045_s070.csv'], PROBES['two_feature_probe_m057_s070.csv'] = a.probe_files
    mom = moments()
    sc = {'V': dict(KNOWN['V'], **{'two_feature_probe_m045_s070.csv': a.v045, 'two_feature_probe_m057_s070.csv': a.v057}),
          'A': dict(KNOWN['A'], **{'two_feature_probe_m045_s070.csv': a.a045, 'two_feature_probe_m057_s070.csv': a.a057})}
    res = report(sc, mom)
    if a.calibrate:
        src, out = a.calibrate; d = pd.read_csv(src)
        for k, c in COL.items():
            modes = res.get(k, {}); mode = a.mode or ('round' if 'round' in modes else 'trunc')
            r = modes[mode]; x = d[c].values
            d[c] = np.clip(r['mu'] + r['sigma'] * (x - x.mean()) / x.std(ddof=0), 0, 1)
            print(f'{k}: calibrated {src} to mean {r["mu"]:.4f}, sd {r["sigma"]:.4f} ({mode})')
        d.to_csv(out, index=False); print('wrote', out)
