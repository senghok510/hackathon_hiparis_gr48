"""Score texts with the induced (word2vec-extrapolated) lexicon: SIF-weighted means plus negation flip.
Usage: python score_induced.py <in_parquet_with_clean_text_source> <out_parquet>"""
import sys, pickle
sys.path.insert(0, '/home/nucrow/W/HiParis/Hickathon/work')
import numpy as np, pandas as pd
from lexfeat import tokenize, FR_SOURCES, NEG_EN, NEG_FR

CACHE = '/home/nucrow/W/HiParis/Hickathon/work/cache'
LEX = pickle.load(open(f'{CACHE}/induced_lexicon.pkl', 'rb'))
FREQ = pickle.load(open(f'{CACHE}/word_freq.pkl', 'rb'))


def feats(text, source, a=1e-4):
    grp = 'fr' if source in FR_SOURCES else 'en'
    lex, (cnt, n) = LEX[grp], FREQ[grp]
    neg = NEG_FR if grp == 'fr' else NEG_EN
    toks = tokenize(text, source)
    v, ar, w, last = [], [], [], -10
    for i, t in enumerate(toks):
        if t in neg:
            last = i
        s = lex.get(t)
        if s is None:
            continue
        wt = a / (a + cnt.get(t, 0) / n)
        v.append(-0.5 * s[0] if i - last <= 3 else s[0]); ar.append(s[1]); w.append(wt)
    if not w:
        return np.nan, np.nan, np.nan
    w = np.array(w); v = np.array(v); ar = np.array(ar)
    return (v * w).sum() / w.sum(), (ar * w).sum() / w.sum(), (np.abs(v) * w).sum() / w.sum()


if __name__ == '__main__':
    df = pd.read_parquet(sys.argv[1], columns=['clean_text', 'source'])
    r = [feats(t or '', s) for t, s in zip(df.clean_text, df.source)]
    pd.DataFrame(r, columns=['w2v_V', 'w2v_A', 'w2v_absV'], index=df.index).to_parquet(sys.argv[2])
