"""Run the archived multiview expert model from raw supplied features and native text.

Reproduces the expert-only identity output from ``models_08.joblib`` using
only raw tabular feature families and native text TF-IDF/SVD views. No baseline
two-feature predictions and no validation-proxy scores are used.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from metrics import COLS, ROOT, calibrate
from research_next import FrozenView  # noqa: F401 - required to unpickle bundle.


def predict_chunk(frame: pd.DataFrame, bundle: dict, families: dict) -> np.ndarray:
    """Compute uncalibrated (V, A) expert-ensemble scores for one data chunk."""
    text = frame["clean_text"].fillna("").astype(str)
    views = {
        family: frame[cols].to_numpy(dtype=np.float64)
        for family, cols in families.items()
        if family not in ("E", "I")
    }
    for family, (vectorizer, svd) in bundle["ei"].items():
        views[family] = svd.transform(vectorizer.transform(text))

    target_scores = []
    for target in "VA":
        family_preds = [
            (model.predict(view.transform(views[family])) - mu) / sd
            for family, (view, model, mu, sd) in bundle["models"][target].items()
        ]
        target_scores.append(np.mean(family_preds, axis=0))
    return np.column_stack(target_scores)


def main() -> None:
    """CLI entry point for chunked inference with Ashot's archived expert bundle."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "data" / "raw" / "x_test_final.csv.gz",
        help="Path to raw test CSV (gzip or plain).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "reproduced_ashot_identity.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=(
            ROOT / "archive" / "ashot" / "results" / "08_full_test" / "models_08.joblib"
        ),
        help="Path to archived expert model bundle.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=5_000,
        help="CSV streaming batch size.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional row cap for quick subset verification.",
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
            f"Raw test file not found: {args.input}. "
            "Place x_test_final.csv.gz under data/raw/ or pass --input."
        )

    families = json.loads((ROOT / "configs" / "feature_families.json").read_text())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        bundle = joblib.load(args.model)

    needed_cols = ["id", "clean_text"] + [
        col
        for family, cols in families.items()
        if family not in ("E", "I")
        for col in cols
    ]

    row_ids: list = []
    score_chunks: list[np.ndarray] = []
    remaining = args.max_rows

    with threadpool_limits(limits=args.threads):
        for chunk in pd.read_csv(
            args.input, usecols=needed_cols, chunksize=args.chunk_size
        ):
            if remaining is not None:
                if remaining <= 0:
                    break
                chunk = chunk.iloc[:remaining]
                remaining -= len(chunk)
            row_ids.extend(chunk["id"].tolist())
            score_chunks.append(predict_chunk(chunk, bundle, families))
            print(f"Predicted {len(row_ids)} rows", flush=True)

    raw_scores = np.vstack(score_chunks)
    calibrated = calibrate(raw_scores)
    out = pd.DataFrame(
        {
            "id": row_ids,
            COLS[0]: calibrated[:, 0],
            COLS[1]: calibrated[:, 1],
        }
    )

    if args.max_rows is None:
        template = pd.read_csv(ROOT / "data" / "y_test_zero.csv", usecols=["id"])
        out = template.merge(out, how="left", on="id", validate="one_to_one")
        if (
            len(out) != len(template)
            or out.isna().any().any()
            or not out[COLS].ge(0.0).all().all()
            or not out[COLS].le(1.0).all().all()
        ):
            raise ValueError("Invalid output: missing values or out-of-range predictions")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False, float_format="%.12f")
    np.savez_compressed(
        args.output.with_suffix(".raw.npz"), ids=row_ids, scores=raw_scores
    )
    print("Wrote", args.output)


if __name__ == "__main__":
    main()
