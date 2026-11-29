"""Label-free inference pipeline, v2 (the old E2 pipeline is kept as predict_e2.py).

Writes a CSV in the leaderboard template format (id, valence_chunks_weighted_mean, arousal_chunks_weighted_mean) to
a LOCAL path. It never submits anything. No labels, no external API and no pretrained model beyond the provided
GloVe/NRC-derived columns are used: the students, the induced lexicon and the native TF-IDF are trained from scratch
on the training texts by train_v2.py (run that first).

Output scale: predictions are train-referenced normal scores mapped to (mean, sd) per target. The default is the
label-free minimax-regret hedge (V 0.49/0.12, A 0.46/0.15); set --v-scale / --a-scale once the scale is known.

Usage: python predict.py <x_csv> <out_csv> [--feats cache/test_feats.parquet] [--v-scale M SD] [--a-scale M SD]
"""
import os, sys, argparse, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np, pandas as pd
from multiprocessing import Pool
from lexfeat import rule_features
from train_v2 import PROVIDED
import v2


def _w2v(chunk):
    from score_induced import feats
    return [feats(t, s)[0] for t, s in zip(chunk.clean_text, chunk.source)]


def lexicon_and_w2v(df, with_lexicon=True, n_proc=11):
    """Our NRC v2.1 lexicon features (lx_*) and the induced-lexicon valence, computed in parallel."""
    import build_feats
    cut = np.linspace(0, len(df), 97).astype(int)
    parts = [df.iloc[a:b][['clean_text', 'source']] for a, b in zip(cut[:-1], cut[1:])]
    with Pool(n_proc, initializer=build_feats._init) as p:
        lx = pd.concat(p.map(build_feats._lex, parts)).reset_index(drop=True) if with_lexicon else None
        w2v = np.concatenate([np.asarray(x, float) for x in p.map(_w2v, parts)])
    return lx, w2v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('x_csv'); ap.add_argument('out_csv')
    ap.add_argument('--feats', help='parquet with precomputed lx_* features (from build_feats.py), matched by id')
    ap.add_argument('--v-scale', nargs=2, type=float, metavar=('MEAN', 'SD'))
    ap.add_argument('--a-scale', nargs=2, type=float, metavar=('MEAN', 'SD'))
    a = ap.parse_args()
    t0 = time.time()
    df = pd.read_csv(a.x_csv, usecols=['id', 'source', 'clean_text'] + PROVIDED, engine='pyarrow')
    df['clean_text'] = df.clean_text.fillna('')
    if a.feats:
        lx = pd.read_parquet(a.feats)
        lx = df[['id']].merge(lx[['id'] + [c for c in lx.columns if c.startswith('lx_')]], on='id', how='left')
        assert lx.lx_v.notna().mean() > 0.5, 'feature parquet does not match these ids'
        df = pd.concat([df, lx.drop(columns='id')], axis=1)
        _, df['w2v_V'] = lexicon_and_w2v(df, with_lexicon=False)
    else:
        lx, w2v = lexicon_and_w2v(df)
        df = pd.concat([df, lx], axis=1); df['w2v_V'] = w2v
    rf = rule_features(df); df[list(rf.columns)] = rf
    print(f'features for {len(df)} rows ({time.time() - t0:.0f}s)', flush=True)

    A = v2.load()
    D = v2.add_indicators(df, A)
    scale = {k: tuple(s) for k, s in (('V', a.v_scale), ('A', a.a_scale)) if s}
    P = v2.Scorer(A).predict(D, scale)
    out = pd.DataFrame({'id': df.id, 'valence_chunks_weighted_mean': P['V'], 'arousal_chunks_weighted_mean': P['A']})
    out.to_csv(a.out_csv, index=False)
    print(f'wrote {a.out_csv} {out.shape} ({time.time() - t0:.0f}s)')
    print(out.drop(columns='id').describe().round(3).to_string())


if __name__ == '__main__':
    main()
