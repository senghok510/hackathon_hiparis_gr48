"""Compatibility implementation for archived ``FrozenView`` transformers.

Restores the persisted ``med`` / ``maps`` / ``mu`` / ``sd`` midrank rank-map
transformation used by Ashot's multiview expert bundle so the archived pickle
loads and executes identically without the original notebook module.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtri

SD_EPS = 1e-10


class FrozenView:
    """Empirical midrank (uniform or Gaussian) column transformer with z-scaling."""

    def fit(self, values: np.ndarray, mode: str) -> FrozenView:
        """Fit column medians, empirical midrank CDF maps, and standardization stats."""
        arr = np.asarray(values, dtype=np.float64)
        self.mode = mode

        finite = np.isfinite(arr)
        clean = np.where(finite, arr, np.nan)
        self.med = np.nan_to_num(np.nanmedian(clean, axis=0))
        filled = np.where(finite, arr, self.med)

        n_rows, n_cols = filled.shape
        self.maps: list[tuple[np.ndarray, np.ndarray]] = []
        transformed = np.empty((n_rows, n_cols), dtype=np.float64)
        for col_idx in range(n_cols):
            col = filled[:, col_idx]
            uniq, counts = np.unique(col, return_counts=True)
            midranks = (np.cumsum(counts) - counts / 2.0) / n_rows
            self.maps.append((uniq, midranks))
            transformed[:, col_idx] = np.interp(col, uniq, midranks)

        if mode == "midrank_normal":
            transformed = ndtri(transformed)
        elif mode != "midrank_uniforme":
            raise ValueError(f"Unsupported transform mode: {mode}")

        self.mu = transformed.mean(axis=0)
        sd = transformed.std(axis=0)
        self.sd = np.where(sd > SD_EPS, sd, 1.0)
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        """Apply fitted median imputation, midrank mapping, and standardization."""
        arr = np.asarray(values, dtype=np.float64)
        filled = np.where(np.isfinite(arr), arr, self.med)

        transformed = np.empty_like(filled, dtype=np.float64)
        for col_idx, (uniq, ranks) in enumerate(self.maps):
            transformed[:, col_idx] = np.interp(filled[:, col_idx], uniq, ranks)

        if self.mode == "midrank_normal":
            transformed = ndtri(transformed)
        elif self.mode != "midrank_uniforme":
            raise ValueError(f"Unsupported archived transform: {self.mode}")

        return ((transformed - self.mu) / self.sd).astype(np.float32)
