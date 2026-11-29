"""Tokenize text_en (GloVe recipe + punctuation tokens) for all rows; map to GloVe-6B vocab.
Writes feat/tok_ids.npy (int32, concatenated), feat/tok_off.npy, feat/glove_vocab.txt, feat/glove300.npy, feat/glove50.npy.
Token stream: letter runs ([^\W\d_]+) + single punctuation chars from a fixed set + digit runs -> '0'.
Letter-token-only GloVe mean reproduces family D."""
import re, numpy as np, pandas as pd, time, sys
from multiprocessing import Pool
sys.path.insert(0, '/workspace/va/scripts')
ROOT = '/workspace/va'
t0 = time.time()
words = []; vec50 = []
with open(f'{ROOT}/ext/glove.6B.50d.txt', encoding='utf8') as f:
    for line in f:
        p = line.rstrip().split(' '); words.append(p[0]); vec50.append(np.asarray(p[1:], np.float32))
vec50 = np.stack(vec50)
w2i = {w: i for i, w in enumerate(words)}
vec300 = np.zeros((len(words), 300), np.float32)
with open(f'{ROOT}/ext/glove.6B.300d.txt', encoding='utf8') as f:
    for line in f:
        p = line.rstrip().split(' ')
        i = w2i.get(p[0])
        if i is not None: vec300[i] = np.asarray(p[1:], np.float32)
np.save(f'{ROOT}/feat/glove50.npy', vec50); np.save(f'{ROOT}/feat/glove300.npy', vec300.astype(np.float16))
open(f'{ROOT}/feat/glove_vocab.txt', 'w', encoding='utf8').write('\n'.join(words))
print('glove loaded', len(words), time.time() - t0, flush=True)
TOK = re.compile(r"[^\W\d_]+|\d+|[!?.,;:()\"'\-]")
UNK = -1

def enc(texts):
    out = []
    for t in texts:
        ids = []
        for m in TOK.findall((t or '').lower()):
            if m[0].isdigit(): ids.append(w2i.get('0', UNK))
            else: ids.append(w2i.get(m, UNK))
        out.append(np.asarray(ids, np.int32))
    return out

if __name__ == '__main__':
    tx = pd.read_parquet(f'{ROOT}/feat/text.parquet', columns=['id', 'text_en'])
    with Pool(64) as p:
        parts = p.map(enc, np.array_split(tx.text_en.values, 512))
    seqs = [s for part in parts for s in part]
    lens = np.array([len(s) for s in seqs], np.int64)
    off = np.concatenate([[0], np.cumsum(lens)])
    np.save(f'{ROOT}/feat/tok_ids.npy', np.concatenate(seqs)); np.save(f'{ROOT}/feat/tok_off.npy', off)
    np.save(f'{ROOT}/feat/tok_rowid.npy', tx.id.values)
    print('tokens', lens.sum(), 'mean', lens.mean(), 'p50/p95/p99', np.percentile(lens, [50, 95, 99]), 'unk', (np.concatenate(seqs) < 0).mean(), time.time() - t0)
