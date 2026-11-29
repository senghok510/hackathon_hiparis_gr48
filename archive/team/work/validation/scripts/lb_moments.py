"""What do our leaderboard scores (Lin's CCC per target) say about the hidden target distribution?

CCC_i = 2 c_i / (s_i^2 + sigma^2 + (m_i - mu)^2), with c_i = cov(x_i, y). The submissions' moments (m_i, s_i)
are known; mu, sigma and every c_i are not. Three handles:
  1. Pairs that are exact monotone transforms of each other (proxy_x2.5 <-> T1_rangnormal, B4 = top quartile of
     proxy) share one ranking, so if E[y | ranking] is linear in the normal scores, c_i is known up to one common
     factor and the ratio of their two scores pins down a function of (mu, sigma).
  2. Feasibility: the implied covariances must fit a valid joint covariance, R^2 = c' S^-1 c / sigma^2 <= 1.
  3. A "proxy-proportional" model y = a * proxy + independent noise, using the 1% mock on test rows:
     c_i = a * cov(x_i, proxy); fit (a, mu, sigma) to all scores and look at the residuals.
Scores are rounded to 0.01, so every score is treated as the interval [s - 0.005, s + 0.005].
Usage: python lb_moments.py
"""
import glob, os, warnings
import numpy as np, pandas as pd
from scipy.stats import skew
from scipy.optimize import minimize, least_squares
warnings.filterwarnings('ignore')

W = '/home/nucrow/W/HiParis/Hickathon/work'
SUB = f'{W}/submissions'
LB = {  # transcribed from the two leaderboard screenshots (interim scores)
    'V': {'W1_principal.csv': 0.36, 'B4_quartile4.csv': 0.10, 'proxy_x2.5.csv': 0.26, 'submission_P4_phi.csv': 0.18,
          'submission_two_feature.csv': 0.43, 'submission_M3.csv': 0.28, 'submission_lightgbm.csv': 0.26},
    'A': {'W1_principal.csv': 0.15, 'submission_gam.csv': 0.23, 'arousal_ridge_stack_nrc.csv': 0.24,
          'T1_rangnormal.csv': 0.16, 'proxy_x2.5.csv': 0.15, 'submission_two_feature.csv': 0.23,
          'submission_M3.csv': 0.12, 'submission_lightgbm.csv': 0.09},
}
COL = {'V': 'valence_chunks_weighted_mean', 'A': 'arousal_chunks_weighted_mean'}
H = 0.005  # rounding half-width


def ccc(x, y):
    return 2 * np.mean((x - x.mean()) * (y - y.mean())) / (x.var() + y.var() + (x.mean() - y.mean()) ** 2)


subs = {f: pd.read_csv(f) for f in sorted(glob.glob(f'{SUB}/*.csv'))}
subs = {os.path.basename(k): v for k, v in subs.items()}
ids = next(iter(subs.values())).id.values
mock = pd.read_csv(f'{W}/validation/y_test_1pct_mock.csv')
pos = pd.Series(np.arange(len(ids)), index=ids).loc[mock.id].values

pd.set_option('display.width', 250)
report = {}
for k in ('V', 'A'):
    X = pd.DataFrame({f: d[COL[k]].values.astype(float) for f, d in subs.items()})
    J = mock[COL[k]].values
    rows = []
    for f in X:
        x = X[f].values
        rows.append(dict(file=f, lb=LB[k].get(f, np.nan), mean=x.mean(), var=x.var(), sd=x.std(),
                         skew=skew(x) if x.std() > 0 else np.nan, proxy_ccc=ccc(x[pos], J) if x.std() > 0 else np.nan,
                         proxy_r=np.corrcoef(x[pos], J)[0, 1] if x.std() > 0 else np.nan))
    T = pd.DataFrame(rows)
    print(f'\n=========== {k}: moments of each submission (full test, n={len(ids)}) and agreement with mock (n={len(J)})')
    print(T.round(4).to_string(index=False))
    print(f'mock on test: mean {J.mean():.3f} sd {J.std():.3f} skew {skew(J):.2f}')
    report[k] = T

    scored = [f for f in LB[k] if f in X]
    m = X[scored].mean().values; s2 = X[scored].var(ddof=0).values; S = np.cov(X[scored].values, rowvar=False, ddof=0)
    lb = np.array([LB[k][f] for f in scored])
    Sinv = np.linalg.pinv(S)

    # ---- grid over (mu, sigma): R^2 lower bound (scores free within rounding) -------------------------------
    mus = np.round(np.arange(0.0, 1.0001, 0.01), 3); sigs = np.round(np.arange(0.01, 0.401, 0.005), 3)
    R2min = np.full((len(mus), len(sigs)), np.nan)
    for a_, mu in enumerate(mus):
        for b_, sg in enumerate(sigs):
            D = s2 + sg ** 2 + (m - mu) ** 2
            lo, hi = (lb - H) * D / 2, (lb + H) * D / 2
            c0 = np.clip(np.zeros_like(lo), lo, hi)
            r = minimize(lambda c: c @ Sinv @ c, c0, jac=lambda c: 2 * Sinv @ c, bounds=list(zip(lo, hi)), method='L-BFGS-B')
            R2min[a_, b_] = r.fun / sg ** 2
    feas = R2min <= 1
    print(f'\n[{k}] feasible (R^2<=1) region: sigma >= {sigs[feas.any(0)].min():.3f}; '
          f'mu range {mus[feas.any(1)].min():.2f}-{mus[feas.any(1)].max():.2f}')
    for sg in (0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.25):
        b_ = np.argmin(np.abs(sigs - sg)); ok = mus[R2min[:, b_] <= 1]
        best = mus[np.nanargmin(R2min[:, b_])]
        print(f'   sigma={sg:.2f}: feasible mu {ok.min() if len(ok) else "-"}..{ok.max() if len(ok) else "-"}, '
              f'min R^2 {np.nanmin(R2min[:, b_]):.2f} at mu={best:.2f}')

    # ---- exact pairs ---------------------------------------------------------------------------------------
    t1 = X['T1_rangnormal.csv'].values
    def pair_curve(fa, fb, basis):
        """mu/sigma combos consistent with score(fa)/score(fb) if E[y|ranking] is linear in `basis`."""
        xa, xb = X[fa].values, X[fb].values
        ratio_c = np.cov(xa, basis)[0, 1] / np.cov(xb, basis)[0, 1]
        out = []
        for mu in mus:
            for sg in sigs:
                Da = xa.var() + sg ** 2 + (xa.mean() - mu) ** 2; Db = xb.var() + sg ** 2 + (xb.mean() - mu) ** 2
                pred = ratio_c * Db / Da  # predicted score(fa)/score(fb)
                lo = (LB[k][fa] - H) / (LB[k][fb] + H); hi = (LB[k][fa] + H) / (LB[k][fb] - H)
                if lo <= pred <= hi:
                    out.append((mu, sg))
        return pd.DataFrame(out, columns=['mu', 'sigma'])
    pairs = [('T1_rangnormal.csv', 'proxy_x2.5.csv')] if k == 'A' else [('B4_quartile4.csv', 'proxy_x2.5.csv')]
    for fa, fb in pairs:
        for bname, basis in (('normal scores (T1)', t1), ('proxy scale', X['proxy_x2.5.csv'].values)):
            Cv = pair_curve(fa, fb, basis)
            Cv = Cv.merge(pd.DataFrame([(mu, sg) for i, mu in enumerate(mus) for j, sg in enumerate(sigs) if feas[i, j]],
                                       columns=['mu', 'sigma']), on=['mu', 'sigma'])
            g = Cv.groupby('sigma').mu.agg(['min', 'max'])
            print(f'\n[{k}] pair {fa} vs {fb}, y linear in {bname}: consistent & feasible (mu range per sigma):')
            print('   ' + ', '.join(f'σ={sg:.3f}: μ {r["min"]:.2f}–{r["max"]:.2f}' for sg, r in g.iloc[::2].iterrows()))
            if k == 'A':
                K = (Cv.sigma ** 2 + (Cv.mu - X[fa].mean()) ** 2)
                print(f'   => sigma^2 + (mu - {X[fa].mean():.3f})^2 in [{K.min():.4f}, {K.max():.4f}], '
                      f'i.e. sqrt in [{np.sqrt(K.min()):.3f}, {np.sqrt(K.max()):.3f}]')

    # ---- proxy-proportional model --------------------------------------------------------------------------
    cJ = np.array([np.cov(X[f].values[pos], J)[0, 1] for f in scored])
    sdJ = J.std()
    def resid(p):
        a, mu, sg = p
        return (2 * a * cJ / (s2 + sg ** 2 + (m - mu) ** 2) - lb) / H
    best = None
    for mu0 in (0.2, 0.35, 0.5, 0.65):
        for sg0 in (0.05, 0.1, 0.2):
            r = least_squares(resid, [0.3, mu0, sg0], bounds=([-5, -1, 0.005], [5, 2, 1]))
            if best is None or r.cost < best.cost:
                best = r
    a, mu, sg = best.x
    pred = 2 * a * cJ / (s2 + sg ** 2 + (m - mu) ** 2)
    print(f'\n[{k}] proxy-proportional fit y = a*proxy + noise: a={a:.3f}, mu={mu:.3f}, sigma={sg:.3f}, '
          f'implied corr(y, proxy)={a * sdJ / sg:.2f}, RMS residual {np.sqrt(np.mean((pred - lb) ** 2)):.3f}')
    print(pd.DataFrame({'file': scored, 'lb': lb, 'fit': pred.round(3), 'cov_with_proxy': cJ.round(5)}).to_string(index=False))
    np.save(f'{W}/validation/results/lb_R2min_{k}.npy', R2min)
for k in report:
    report[k].assign(target=k).to_csv(f'{W}/validation/results/lb_submission_moments_{k}.csv', index=False)
