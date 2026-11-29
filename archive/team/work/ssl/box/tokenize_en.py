"""Word-level tokenisation of text_en (all 1.24M rows) for the from-scratch token transformer.
Vocab = top-50k words of deduplicated TRAIN texts + punctuation + specials. Writes /workspace/hick/tok/."""
import re, os, numpy as np, pandas as pd
from collections import Counter
from multiprocessing import Pool
OUT = '/workspace/hick/tok'; os.makedirs(OUT, exist_ok=True)
TOK = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?|\d+(?:[.,]\d+)*|\.\.\.|…|[!?.,;:()\"«»\[\]]")
SPECIAL = ['[PAD]', '[UNK]', '[MASK]', '[CLS]', '[NUM]', '[EOS_P]']   # [EOS_P] hides sentence-final . ! ?
PUNCT = ['!', '?', '.', ',', ';', ':', '(', ')', '"', '...', '[', ']']

def toks(t):
    out = []
    for w in TOK.findall(t.lower()):
        if w[0].isdigit(): out.append('[NUM]')
        elif w in ('…',): out.append('...')
        elif w in ('«', '»'): out.append('"')
        else: out.append(w)
    return out

def count(texts):
    c = Counter()
    for t in texts: c.update(x for x in toks(t) if x not in PUNCT and not x.startswith('['))
    return c

def enc(texts):
    res = []
    for t in texts:
        a = [VOC.get(x, 1) for x in toks(t)][:1024]
        res.append(np.asarray(a, np.uint16))
    return res

if __name__ == '__main__':
    d = pd.read_parquet('/workspace/hick/tr/text_en_all.parquet')
    d['text_en'] = d.text_en.fillna('')
    tr = d[d.split == 'train'].drop_duplicates('text_en')
    chunks = np.array_split(tr.text_en.values, 320)
    with Pool(72) as p:
        c = sum(p.map(count, chunks), Counter())
    words = [w for w, n in c.most_common(50000 - len(SPECIAL) - len(PUNCT)) if n >= 5]
    vocab = SPECIAL + PUNCT + words
    open(f'{OUT}/vocab.txt', 'w').write('\n'.join(vocab))
    VOC = {w: i for i, w in enumerate(vocab)}
    with Pool(72) as p:
        parts = p.map(enc, np.array_split(d.text_en.values, 640))
    seqs = [s for part in parts for s in part]
    lens = np.array([len(s) for s in seqs], np.int64)
    off = np.concatenate([[0], np.cumsum(lens)])
    np.save(f'{OUT}/tokens.npy', np.concatenate(seqs).astype(np.uint16))
    np.save(f'{OUT}/offsets.npy', off)
    meta = d[['id', 'split', 'source']].copy()
    meta['dup_first'] = ~d.duplicated(['split', 'text_en'])
    meta.to_parquet(f'{OUT}/meta.parquet')
    unk = sum((s == 1).sum() for s in seqs) / lens.sum()
    print('vocab', len(vocab), 'tokens', lens.sum(), 'mean len', lens.mean(), 'p95', np.percentile(lens, 95), 'unk rate', unk)
