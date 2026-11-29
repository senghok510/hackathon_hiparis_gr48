"""Translation-free variant: word-level tokens of the native clean_text (French rows stay French).
Same format as tokenize_en.py; writes /workspace/hick/tok_native/. GloVe init only matches English words."""
import os, re, numpy as np, pandas as pd
from collections import Counter
from multiprocessing import Pool
import tokenize_en as E
OUT = '/workspace/hick/tok_native'; os.makedirs(OUT, exist_ok=True)
E.TOK = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?|\d+(?:[.,]\d+)*|\.\.\.|…|[!?.,;:()\"«»\[\]]")

if __name__ == '__main__':
    d = pd.concat([pd.read_parquet('/workspace/hick/ssl/train_text.parquet').assign(split='train'),
                   pd.read_parquet('/workspace/hick/ssl/test_text.parquet').assign(split='test')], ignore_index=True)
    src = pd.concat([pd.read_parquet('/workspace/hick/ssl/train_feats.parquet', columns=['id', 'source']),
                     pd.read_parquet('/workspace/hick/ssl/test_feats.parquet', columns=['id', 'source'])])
    d = d.merge(src, on='id'); d['text_en'] = d.clean_text.fillna('').str.replace('’', "'")
    tr = d[d.split == 'train'].drop_duplicates('text_en')
    with Pool(72) as p:
        c = sum(p.map(E.count, np.array_split(tr.text_en.values, 320)), Counter())
    words = [w for w, n in c.most_common(65000 - len(E.SPECIAL) - len(E.PUNCT)) if n >= 5]
    vocab = E.SPECIAL + E.PUNCT + words
    open(f'{OUT}/vocab.txt', 'w').write('\n'.join(vocab))
    E.VOC = {w: i for i, w in enumerate(vocab)}
    with Pool(72) as p:
        parts = p.map(E.enc, np.array_split(d.text_en.values, 640))
    seqs = [s for part in parts for s in part]
    lens = np.array([len(s) for s in seqs], np.int64)
    np.save(f'{OUT}/tokens.npy', np.concatenate(seqs).astype(np.uint16))
    np.save(f'{OUT}/offsets.npy', np.concatenate([[0], np.cumsum(lens)]))
    meta = d[['id', 'split', 'source']].copy(); meta['dup_first'] = ~d.duplicated(['split', 'text_en'])
    meta.to_parquet(f'{OUT}/meta.parquet')
    print('vocab', len(vocab), 'tokens', lens.sum())
