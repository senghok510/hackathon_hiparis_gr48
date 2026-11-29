"""Rebuild flat token ID arrays using the frozen vocabulary and GloVe/NRC lookup.

Run ``src/build_text_en.py`` first. This script tokenizes English-view text
against ``models/token/vocab.txt`` without fitting a new tokenizer or model.
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import ROOT

MAX_TOKENS_PER_ROW = 1024
UNK_TOKEN_ID = 1
TOKEN_RE = re.compile(
    r"[^\W\d_]+(?:'[^\W\d_]+)?|\d+(?:[.,]\d+)*|\.\.\.|…|[!?.,;:()\"«»\[\]]"
)


def tokenize(text: str) -> list[str]:
    """Tokenize text into normalized word, numeric, and punctuation tokens."""
    out: list[str] = []
    for word in TOKEN_RE.findall(str(text).lower()):
        if word[0].isdigit():
            word = "[NUM]"
        elif word == "…":
            word = "..."
        elif word in ("«", "»"):
            word = '"'
        out.append(word)
    return out


# Preserve backward-compatible function name for external callers.
tokens = tokenize


def main() -> None:
    """CLI entry point for preparing token arrays and metadata."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "outputs" / "text_en_all.parquet",
        help="Input English text view Parquet file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "token_data",
        help="Output directory for tokens.npy, offsets.npy, and metadata.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.input)
    vocab = (ROOT / "models" / "token" / "vocab.txt").read_text().split("\n")
    mapping = {word: idx for idx, word in enumerate(vocab)}

    sequences = [
        np.asarray(
            [mapping.get(word, UNK_TOKEN_ID) for word in tokenize(text)][
                :MAX_TOKENS_PER_ROW
            ],
            dtype=np.uint16,
        )
        for text in df["text_en"].fillna("")
    ]
    lengths = np.asarray([len(seq) for seq in sequences], dtype=np.int64)
    np.save(args.output_dir / "tokens.npy", np.concatenate(sequences))
    np.save(args.output_dir / "offsets.npy", np.r_[0, np.cumsum(lengths)])

    meta = df[["id", "split", "source"]].copy()
    meta["dup_first"] = ~df.duplicated(["split", "text_en"])
    meta.to_parquet(args.output_dir / "meta.parquet", index=False)

    for filename in ("vocab.txt", "lex.npz"):
        shutil.copy2(ROOT / "models" / "token" / filename, args.output_dir / filename)
    shutil.copy2(
        ROOT / "data" / "training" / "token_eval_ids.parquet",
        args.output_dir / "eval_ids.parquet",
    )
    print("Prepared", len(df), "rows and", int(lengths.sum()), "tokens")


if __name__ == "__main__":
    main()
