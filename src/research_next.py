"""Rank-based feature transform used by Ashot's expert models.

The archived model bundle was pickled with ``research_next.FrozenView``, so
this module name, the class name and its attributes (``mode``, ``med``,
``maps``, ``mu``, ``sd``) must stay unchanged for the bundle to load.

The transform, per column:
    1. replace non-finite values by the column median seen at fit time;
    2. map each value to its mid-rank in the fit data (a value in (0, 1));
    3. optionally push the ranks through the inverse normal CDF;
    4. standardise with the fit-time mean and standard deviation.
"""
import numpy as np
from scipy.special import ndtri

SUPPORTED_MODES = ('midrank_normal', 'midrank_uniforme')


class FrozenView:
    """Mid-rank (optionally Gaussianised) transform frozen at fit time."""

    def fit(self, x, mode):
        """Learn medians, rank maps and moments from ``x``.

        Args:
            x: 2-D array of shape (rows, features).
            mode: ``'midrank_normal'`` or ``'midrank_uniforme'``.

        Returns:
            self, to allow ``FrozenView().fit(x, mode).transform(x)``.
        """
        if mode not in SUPPORTED_MODES:
            raise ValueError(f'Unsupported transform: {mode}')
        x = np.asarray(x, dtype=np.float64)
        self.mode = mode
        finite = np.where(np.isfinite(x), x, np.nan)
        self.med = np.nan_to_num(np.nanmedian(finite, axis=0))
        x = np.where(np.isfinite(x), x, self.med)

        self.maps = []
        for column in x.T:
            values, counts = np.unique(column, return_counts=True)
            midranks = (np.cumsum(counts) - counts / 2) / len(column)
            self.maps.append((values, midranks))

        ranks = self._ranks(x)
        self.mu, self.sd = ranks.mean(0), ranks.std(0)
        self.sd = np.where(self.sd > 1e-10, self.sd, 1.0)
        return self

    def transform(self, x):
        """Apply the frozen transform to ``x`` and return float32 values."""
        if self.mode not in SUPPORTED_MODES:
            raise ValueError(f'Unsupported archived transform: {self.mode}')
        x = np.asarray(x, dtype=np.float64)
        x = np.where(np.isfinite(x), x, self.med)
        return ((self._ranks(x) - self.mu) / self.sd).astype(np.float32)

    def _ranks(self, x):
        """Interpolate mid-ranks column by column (Gaussianised if asked)."""
        ranks = np.column_stack([
            np.interp(x[:, j], values, midranks)
            for j, (values, midranks) in enumerate(self.maps)
        ])
        if self.mode == 'midrank_normal':
            ranks = ndtri(ranks)
        return ranks
