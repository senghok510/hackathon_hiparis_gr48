"""Compute native-lexicon + rule features (and label-free composites) for a whole CSV split.
Usage: python build_feats.py <csv> <out.parquet>"""
import sys, pickle
sys.path.insert(0, '/home/nucrow/W/HiParis/Hickathon/work')
import numpy as np, pandas as pd
from multiprocessing import Pool
from lexfeat import LexScorer, rule_features
from composites import composite, VAL_SIGNS, ARO_SIGNS

GIVEN = sorted(set(VAL_SIGNS) | set(ARO_SIGNS))
_L = None


def _init():
    global _L
    _L = LexScorer(pickle.load(open('/home/nucrow/W/HiParis/Hickathon/work/cache/word_freq.pkl', 'rb')))


def _lex(chunk):
    return _L.frame(chunk)


if __name__ == '__main__':
    src, out = sys.argv[1], sys.argv[2]
    given_cols = [c for c in GIVEN if not c.startswith(('lx_', 'r_'))]
    df = pd.read_csv(src, usecols=['id', 'clean_text', 'source'] + given_cols, engine='pyarrow')
    df['clean_text'] = df.clean_text.fillna('')
    sub = df[['clean_text', 'source']]; bounds = np.linspace(0, len(sub), 97).astype(int)
    parts = [sub.iloc[a:b] for a, b in zip(bounds[:-1], bounds[1:])]
    with Pool(11, initializer=_init) as p:
        lx = pd.concat(p.map(_lex, parts))
    rf = rule_features(df)
    D = pd.concat([df, lx, rf], axis=1)
    cV, _ = composite(D, VAL_SIGNS); cA, _ = composite(D, ARO_SIGNS)
    D['U1_V'] = np.where(D.r_proc_short > 0, 0.0, cV).astype(np.float32); D['U1_A'] = cA.astype(np.float32)
    keep = ['id', 'source'] + list(lx.columns) + list(rf.columns) + ['U1_V', 'U1_A']
    D[keep].to_parquet(out)
    print(out, D.shape, D[['U1_V', 'U1_A']].describe().round(3).to_dict())
