"""Pairwise covariance (and correlation) of all numeric features on a train sample.

Usage:
    python covariance_gpu.py <sample.parquet> <out_dir>

The sample is expected to hold `id`, `source` and the 214 numeric feature
columns of x_train_final.csv (see the 10% sample drawn with seed 2026).
Runs on the GPU with CuPy when available, otherwise falls back to NumPy.
Everything is computed in float64.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

try:
    import cupy as xp
    BACKEND = "cupy"
except ImportError:  # CPU fallback
    xp = np
    BACKEND = "numpy"

META = ("id", "source", "clean_text", "date")


def load_features(path):
    """Return (feature names, float64 matrix n_rows x n_features)."""
    table = pq.read_table(path)
    names = [c for c in table.column_names if c not in META]
    X = np.column_stack([table[c].to_numpy().astype(np.float64) for c in names])
    return names, X


def covariance(X):
    """Unbiased sample covariance (ddof=1) and Pearson correlation on the active backend."""
    Xd = xp.asarray(X)
    mu = Xd.mean(axis=0)
    Xc = Xd - mu
    cov = (Xc.T @ Xc) / (Xd.shape[0] - 1)
    sd = xp.sqrt(xp.diag(cov))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = cov / xp.outer(sd, sd)
    if BACKEND == "cupy":
        xp.cuda.Stream.null.synchronize()
        return xp.asnumpy(mu), xp.asnumpy(cov), xp.asnumpy(corr)
    return mu, cov, corr


def write_matrix(path, names, M):
    """Write a square labelled matrix as CSV."""
    with open(path, "w") as f:
        f.write("feature," + ",".join(names) + "\n")
        for name, row in zip(names, M):
            f.write(name + "," + ",".join(repr(float(v)) for v in row) + "\n")


def main(sample_path, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    names, X = load_features(sample_path)
    print(f"backend={BACKEND} rows={X.shape[0]} features={X.shape[1]}")

    t0 = time.perf_counter()
    mu, cov, corr = covariance(X)
    print(f"covariance computed in {time.perf_counter() - t0:.3f}s")

    ref = np.cov(X, rowvar=False)  # CPU check
    print(f"max |gpu - numpy.cov| = {np.abs(cov - ref).max():.3e}")

    write_matrix(out / "train10_covariance.csv", names, cov)
    write_matrix(out / "train10_correlation.csv", names, corr)
    np.savez_compressed(out / "train10_covariance.npz", names=np.array(names),
                        mean=mu, cov=cov, corr=corr, n_rows=X.shape[0])

    sd = np.sqrt(np.diag(cov))
    with open(out / "train10_feature_stats.csv", "w") as f:
        f.write("feature,mean,std,variance\n")
        for n, m, s in zip(names, mu, sd):
            f.write(f"{n},{float(m)!r},{float(s)!r},{float(s * s)!r}\n")

    iu = np.triu_indices(len(names), k=1)
    r = corr[iu]
    order = np.argsort(-np.abs(np.nan_to_num(r)))
    with open(out / "train10_pairs_by_abs_corr.csv", "w") as f:
        f.write("feature_a,feature_b,covariance,correlation\n")
        for k in order:
            i, j = iu[0][k], iu[1][k]
            f.write(f"{names[i]},{names[j]},{float(cov[i, j])!r},{float(corr[i, j])!r}\n")

    zero = [n for n, s in zip(names, sd) if s == 0]
    print("zero-variance features:", zero)
    print(f"pairs with |r| >= 0.95: {(np.abs(r) >= 0.95).sum()}, >= 0.8: {(np.abs(r) >= 0.8).sum()}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
