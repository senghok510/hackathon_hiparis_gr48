"""Build the English text view of every TRAIN and TEST row.

English-source rows keep their ``clean_text``; French-source rows
(Assemblée, Sénat) use the packaged opus-mt-fr-en translations. English
rows come first, matching the historical builder. No translation model,
labels or network access is used.

Usage:
    python src/build_text_en.py [--nrows 10000] [--output PATH]
"""
import argparse
from pathlib import Path

import pandas as pd

from config import DATA_DIR, FRENCH_SOURCES, OUTPUT_DIR, raw_csv

TRANSLATIONS = DATA_DIR / 'features' / 'text_en_french_rows.parquet'


def read_raw_text(nrows=None):
    """Read ``id``, ``source`` and ``clean_text`` of both splits."""
    frames = []
    for split in ['train', 'test']:
        frame = pd.read_csv(raw_csv(split), nrows=nrows,
                            usecols=['id', 'source', 'clean_text'])
        frame['split'] = split
        frames.append(frame)
    raw = pd.concat(frames, ignore_index=True)
    raw['clean_text'] = raw.clean_text.fillna('')
    return raw


def assemble(nrows=None):
    """Return a frame with columns ``id, split, source, text_en``.

    Args:
        nrows: if given, only the first ``nrows`` rows of each split.
    """
    raw = read_raw_text(nrows)
    is_french = raw.source.isin(FRENCH_SOURCES)
    english = raw.loc[~is_french].rename(columns={'clean_text': 'text_en'})

    translations = pd.read_parquet(TRANSLATIONS, columns=['id', 'text_en'])
    assert translations.id.is_unique
    french = raw.loc[is_french, ['id', 'split', 'source']].merge(
        translations, how='left', on='id', validate='one_to_one')
    assert french.text_en.notna().all(), 'Missing French translations'

    columns = ['id', 'split', 'source', 'text_en']
    return pd.concat([english[columns], french], ignore_index=True)


def main():
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--output', type=Path,
                        default=OUTPUT_DIR / 'text_en_all.parquet')
    parser.add_argument('--nrows', type=int, default=None,
                        help='only read the first NROWS rows of each split')
    args = parser.parse_args()

    text = assemble(args.nrows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    text.to_parquet(args.output, index=False, compression='zstd')
    print(text.shape, text.groupby(['split', 'source']).size().to_dict())


if __name__ == '__main__':
    main()
