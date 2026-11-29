"""Family-balanced label-free composites, with every transform fitted once on TRAIN rows.

Each indicator gets an a-priori sign (composites.VAL_SIGNS / ARO_SIGNS), is mapped to a rank-normal score against a
fixed TRAIN reference sample (average rank for ties), averaged within its evidence family, and each family is
standardised with TRAIN moments before the families are averaged with equal weight ("one vote per evidence source").

Why families: several indicators are near-copies (e.g. four NRC statistics), so unit weights let one source dominate.
On the 15k proxy rows, PC1 / factor-analysis / agreement weights all did worse than unit weights (the dominant shared
factor is not the target), while family balancing did better (arousal Spearman 0.65 -> 0.72 before students).

Why a fixed TRAIN reference: train and test were split by unique text, so their composition differs (e.g. French test
rows have more "!"). Ranking test rows among themselves would silently re-centre them; a fixed map does not.
"""
import numpy as np
import pandas as pd
from scipy.special import ndtri


def family_of(col):
    if col.startswith(('nrc_', 'ctx_')):
        return 'nrc'            # provided NRC-VAD statistics and NRC-derived context features
    if col.startswith('lx_'):
        return 'lexicon'        # our native NRC v2.1 scorer (SIF weights, negation, French translations)
    if col.startswith('r_'):
        return 'rules'          # procedural formulas, verdicts, punctuation counts
    if col.startswith(('en_', 'native_')):
        return 'wordlists'      # provided word-list densities and punctuation-sentence fractions
    return col                  # students, induced lexicon, TF-IDF components: each its own family


class RefRank:
    """Rank-normal transform against a fixed reference sample; ties get their average rank; NaN stays NaN."""

    def __init__(self, n_ref=200_000, seed=0):
        self.n_ref, self.seed = n_ref, seed

    def fit(self, x):
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        if len(x) > self.n_ref:
            x = np.random.default_rng(self.seed).choice(x, self.n_ref, replace=False)
        self.ref = np.sort(x)
        return self

    def transform(self, x):
        x = np.asarray(x, dtype=float)
        n = len(self.ref)
        q = (np.searchsorted(self.ref, x, 'left') + np.searchsorted(self.ref, x, 'right')) / (2.0 * n)
        z = ndtri(np.clip(q, 0.5 / n, 1 - 0.5 / n))
        z[~np.isfinite(x)] = np.nan
        return z


class FamilyComposite:
    def __init__(self, signs, family=family_of):
        self.signs, self.family = dict(signs), family

    def fit(self, D):
        self.cols = [c for c in self.signs if c in D]
        missing = sorted(set(self.signs) - set(self.cols))
        if missing:
            raise KeyError(f'indicators missing from the fit frame: {missing}')
        self.rr = {c: RefRank().fit(D[c].values) for c in self.cols}
        self.groups = {}
        for c in self.cols:
            self.groups.setdefault(self.family(c), []).append(c)
        F = self._raw_families(D)
        self.mu, self.sd = F.mean(), F.std()
        return self

    def _raw_families(self, D):
        Z = pd.DataFrame({c: self.signs[c] * self.rr[c].transform(D[c].values) for c in self.cols}, index=D.index)
        return pd.DataFrame({f: Z[cs].mean(axis=1, skipna=True) for f, cs in self.groups.items()})

    def families(self, D):
        """Standardised family scores (NaN where a family has no evidence for that row)."""
        return (self._raw_families(D) - self.mu) / self.sd

    def transform(self, D):
        return self.families(D).mean(axis=1, skipna=True).fillna(0.0).values
