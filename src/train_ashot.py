"""Standalone reconstruction of Ashot's multiview expert architecture.

Trains out-of-family Ridge experts on feature-based linguistic anchor pseudo-
targets without external sentiment labels. Reproduces the documented sampling,
text-group hash split, native TF-IDF/SVD views, and Ridge expert configuration.

Note: The archived bundle (``models_08.joblib``) remains the exact historical
inference reference; any refit may differ slightly across library versions and
SVD numerical details.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from metrics import ROOT
from research_next import FrozenView

DEFAULT_SEED = 42
TRAIN_TOTAL_ROWS = 869_896
RIDGE_ALPHA = 10
SVD_COMPONENTS = 64
SVD_N_ITER = 5
EXPERT_SPECS = {
    "V": ("midrank_normal", "ABDEFGHI", "experts_controle_midrank_normal"),
    "A": ("midrank_uniforme", "ADEFGHI", "students_complet_sans_B"),
}
EI_VECTORIZER_SPECS = [
    ("E", {"analyzer": "word", "ngram_range": (1, 2), "max_features": 30_000}),
    ("I", {"analyzer": "char", "ngram_range": (3, 5), "max_features": 50_000}),
]
_WS_RE = re.compile(r"\s+")


def safe_zscore(values: np.ndarray) -> np.ndarray:
    """Standardize array along axis 0, preserving zero for near-constant columns."""
    arr = np.asarray(values, dtype=np.float64)
    sd = arr.std(axis=0)
    return (arr - arr.mean(axis=0)) / np.where(sd > 1e-10, sd, 1.0)


def normalize_text(text: str) -> str:
    """Casefold and collapse whitespace for exact-text group splitting."""
    return _WS_RE.sub(" ", text.casefold()).strip()


def main() -> None:
    """CLI entry point for reconstructed multiview expert training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "data" / "raw" / "x_train_final.csv.gz",
        help="Path to raw training CSV (gzip or plain).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "refit_ashot" / "models_08.joblib",
        help="Destination path for saved joblib model bundle.",
    )
    parser.add_argument(
        "--sample-n",
        type=int,
        default=60_000,
        help="Approximate random sample size drawn from x_train_final.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=2,
        help="Maximum BLAS/OpenMP thread count.",
    )
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(
            f"Raw training file not found: {args.input}. "
            "Place x_train_final.csv.gz under data/raw/ or pass --input."
        )

    families = json.loads((ROOT / "configs" / "feature_families.json").read_text())
    anchors = json.loads((ROOT / "configs" / "ashot_anchors.json").read_text())

    rng = np.random.default_rng(DEFAULT_SEED)
    keep_prob = min(1.0, args.sample_n / TRAIN_TOTAL_ROWS)
    sampled_parts = []
    for chunk in pd.read_csv(args.input, chunksize=10_000):
        selected = chunk[rng.random(len(chunk)) < keep_prob]
        if len(selected):
            sampled_parts.append(selected)
    train_df = pd.concat(sampled_parts, ignore_index=True)

    text = train_df["clean_text"].fillna("").astype(str)
    groups = text.map(normalize_text)
    fit_mask = (
        pd.util.hash_pandas_object(groups, index=False).to_numpy(np.uint64) % 5 != 0
    )
    if args.sample_n == 60_000:
        assert (
            len(train_df) == 59_644
            and fit_mask.sum() == 45_984
            and (~fit_mask).sum() == 13_660
        )
    if set(groups[fit_mask]) & set(groups[~fit_mask]):
        raise ValueError("Text group leakage detected between fit and ref splits")
    print(
        "Sample / fit / ref",
        len(train_df),
        int(fit_mask.sum()),
        int((~fit_mask).sum()),
        flush=True,
    )

    views = {
        family: train_df.loc[fit_mask, cols].to_numpy(dtype=np.float64)
        for family, cols in families.items()
        if family not in ("E", "I")
    }
    ei_pipelines = {}

    with threadpool_limits(limits=args.threads):
        for family, params in EI_VECTORIZER_SPECS:
            vectorizer = TfidfVectorizer(
                **params, min_df=2, sublinear_tf=True, dtype=np.float32
            )
            tfidf_matrix = vectorizer.fit_transform(text[fit_mask])
            svd = TruncatedSVD(
                SVD_COMPONENTS, n_iter=SVD_N_ITER, random_state=DEFAULT_SEED
            ).fit(tfidf_matrix)
            views[family] = svd.transform(tfidf_matrix)
            ei_pipelines[family] = (vectorizer, svd)
            print("Fitted native SVD", family, flush=True)

        anchor_components: dict[str, dict[str, np.ndarray]] = {}
        nrc_zero_mask = (
            train_df.loc[fit_mask, "nrc_hit_count_log"].to_numpy() == 0
        )
        for target in "VA":
            anchor_components[target] = {}
            for family, terms in anchors[target].items():
                signals = []
                for col, sign in terms:
                    vals = train_df.loc[fit_mask, [col]].to_numpy(dtype=np.float64)
                    view = FrozenView().fit(vals, "midrank_normal")
                    signals.append(sign * view.transform(vals).mean(axis=1))
                score = safe_zscore(np.mean(signals, axis=0))
                if family == "B":
                    score[nrc_zero_mask] = 0.0
                anchor_components[target][family] = score

        models: dict[str, dict[str, tuple]] = {}
        for target, (mode, family_keys, _) in EXPERT_SPECS.items():
            models[target] = {}
            for family in family_keys:
                teacher = safe_zscore(
                    np.mean(
                        [
                            sig
                            for fam, sig in anchor_components[target].items()
                            if fam != family
                        ],
                        axis=0,
                    )
                )
                view = FrozenView().fit(views[family], mode)
                x_view = view.transform(views[family])
                model = Ridge(alpha=RIDGE_ALPHA).fit(x_view, teacher)
                score = model.predict(x_view)
                models[target][family] = (
                    view,
                    model,
                    float(score.mean()),
                    float(score.std()),
                )
            print("Fitted experts", target, list(models[target]), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"ei": ei_pipelines, "models": models, "specs": EXPERT_SPECS}, args.output
    )
    metadata = {
        "sample_rows": len(train_df),
        "fit_rows": int(fit_mask.sum()),
        "ref_rows": int((~fit_mask).sum()),
        "seed": DEFAULT_SEED,
        "supervision": "feature-based linguistic anchors only",
        "status": (
            "reconstructed training implementation; original inference bundle "
            "remains the historical reference"
        ),
    }
    args.output.with_suffix(".fit.json").write_text(json.dumps(metadata, indent=2))
    print("Saved", args.output)


if __name__ == "__main__":
    main()
