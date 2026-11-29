"""Turn the English text view into token-ID arrays for the token model.

The archived training vocabulary is reused as-is so token IDs match the
original model. Run ``build_text_en.py`` first. Nothing is trained here.

Outputs (in ``--output-dir``):
    tokens.npy    all token IDs, concatenated (uint16)
    offsets.npy   start offset of each row in ``tokens.npy``
    meta.parquet  id, split, source and a first-duplicate flag per row
    vocab.txt, lex.npz, eval_ids.parquet  copies of the packaged resources

Usage:
    python src/prepare_token_data.py [--input PATH] [--output-dir DIR]
"""
import argparse
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA_DIR, MODEL_DIR, OUTPUT_DIR

TOKEN_PATTERN = re.compile(
    r"[^\W\d_]+(?:'[^\W\d_]+)?"   # words, optionally with an apostrophe
    r"|\d+(?:[.,]\d+)*"           # numbers
    r"|\.\.\.|…"                  # ellipses
    r"|[!?.,;:()\"«»\[\]]")       # punctuation
MAX_TOKENS = 1024
UNKNOWN_ID = 1
TOKEN_DIR = MODEL_DIR / 'token'


def tokenize(text):
    """Split ``text`` into lower-case tokens with normalised symbols."""
    tokens = []
    for token in TOKEN_PATTERN.findall(str(text).lower()):
        if token[0].isdigit():
            token = '[NUM]'
        elif token == '…':
            token = '...'
        elif token in ('«', '»'):
            token = '"'
        tokens.append(token)
    return tokens


def encode(texts, vocabulary):
    """Map each text to a uint16 array of at most ``MAX_TOKENS`` IDs."""
    index = {word: j for j, word in enumerate(vocabulary)}
    return [
        np.asarray([index.get(token, UNKNOWN_ID)
                    for token in tokenize(text)][:MAX_TOKENS],
                   dtype=np.uint16)
        for text in texts
    ]


def main():
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--input', type=Path,
                        default=OUTPUT_DIR / 'text_en_all.parquet')
    parser.add_argument('--output-dir', type=Path,
                        default=OUTPUT_DIR / 'token_data')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    text = pd.read_parquet(args.input)
    vocabulary = (TOKEN_DIR / 'vocab.txt').read_text().split('\n')
    sequences = encode(text.text_en.fillna(''), vocabulary)
    lengths = np.asarray([len(s) for s in sequences], np.int64)
    np.save(args.output_dir / 'tokens.npy', np.concatenate(sequences))
    np.save(args.output_dir / 'offsets.npy', np.r_[0, np.cumsum(lengths)])

    meta = text[['id', 'split', 'source']].copy()
    meta['dup_first'] = ~text.duplicated(['split', 'text_en'])
    meta.to_parquet(args.output_dir / 'meta.parquet', index=False)

    for name in ['vocab.txt', 'lex.npz']:
        shutil.copy2(TOKEN_DIR / name, args.output_dir / name)
    shutil.copy2(DATA_DIR / 'training' / 'token_eval_ids.parquet',
                 args.output_dir / 'eval_ids.parquet')
    print('Prepared', len(text), 'rows and', int(lengths.sum()), 'tokens')


if __name__ == '__main__':
    main()
