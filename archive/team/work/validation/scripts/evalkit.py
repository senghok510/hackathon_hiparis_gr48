"""Evaluation helpers: score a prediction against the proxy validation labels."""
import numpy as np, pandas as pd

SP = '/tmp/claude-1000/-home-nucrow-W-HiParis-Hickathon/8ad4f59a-1878-4657-8e9c-0a239cadaa29/scratchpad'
EB = pd.read_csv(f'{SP}/web/emobank.csv')
PRIOR = {'V': np.sort((EB.V.values - 1) / 4), 'A': np.sort((EB.A.values - 1) / 4)}


def spearman(a, b):
    return pd.Series(a).rank().corr(pd.Series(b).rank())


def to_prior(pred, k, shrink=1.0):
    """Blind calibration: map prediction ranks onto the EmoBank sentence-level distribution, then
    shrink toward its mean (shrink=1 keeps the full spread; the RMSE-optimal shrink is ~corr)."""
    q = (pd.Series(pred).rank(method='average').values - 0.5) / len(pred)
    x = np.quantile(PRIOR[k], q)
    m = PRIOR[k].mean()
    return m + shrink * (x - m)


def score(val, predV=None, predA=None, name='', by_source=False):
    rows = []
    for k, pred in (('V', predV), ('A', predA)):
        if pred is None:
            continue
        pred = np.asarray(pred, dtype=float)
        y, yp = val[f'{k}_proxy'].values, val[f'{k}_prior'].values
        r = np.corrcoef(pred, y)[0, 1]
        rho = spearman(pred, y)
        # RMSE on the prior-shaped labels with blind prior mapping at a fixed shrink of 0.6
        rmse_blind = np.sqrt(np.mean((to_prior(pred, k, 0.6) - yp) ** 2))
        rmse_const = np.sqrt(np.mean((PRIOR[k].mean() - yp) ** 2))
        row = dict(name=name, target=k, pearson=r, spearman=rho, rmse_prior_blind=rmse_blind, rmse_prior_const=rmse_const)
        if by_source:
            for s, g in val.groupby('source'):
                row[f'rho_{s}'] = spearman(pred[g.index], y[g.index])
        rows.append(row)
    return pd.DataFrame(rows)
