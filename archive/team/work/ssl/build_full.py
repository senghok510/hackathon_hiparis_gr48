"""Baseline feature matrix (provided 214 + rebuilt TF-IDF SVD 128 + v2 indicators 30) for ALL 372,812 test rows,
built exactly like eval_rows.parquet (build_eval.py). Label-free. Output: data/full_base.parquet (float32).
Check: the 3,728 mock test rows must reproduce their eval_rows values.
"""
import sys, time
W = '/home/nucrow/W/HiParis/Hickathon/work'
sys.path.insert(0, W); sys.path.insert(0, f'{W}/ssl')
import numpy as np, pandas as pd, multiprocessing as mp
if __name__ != '__main__': raise SystemExit   # never re-run the body in a worker
mp.set_start_method('fork', force=True)       # python 3.14 defaults to forkserver
import v2
from predict import lexicon_and_w2v

D = f'{W}/ssl/data'
t0 = time.time()
log = lambda s: print(f'[{time.time() - t0:5.0f}s] {s}', flush=True)
meta = {'id', 'part', 'source', 'V', 'A', 'Vr', 'Ar', 'clean_text', 'date'}
te = pd.read_parquet(f'{D}/test_feats.parquet')
PROV = [c for c in te.columns if c not in meta]
te = te.merge(pd.read_parquet(f'{D}/test_text.parquet'), on='id', how='left')
te = te.merge(pd.read_parquet(f'{W}/cache/test_feats.parquet').drop(columns=['source']), on='id', how='left')
for fam in ('word', 'char'):
    te = te.merge(pd.read_parquet(f'{W}/cache/tfidf_svd/svd_{fam}.parquet', filters=[('id', '>=', 869896)]), on='id', how='left')
te['clean_text'] = te.clean_text.fillna('')
log(f'loaded {te.shape}')
_, te['w2v_V'] = lexicon_and_w2v(te, with_lexicon=False, n_proc=10)
log('w2v done')
A = v2.load()
parts = []
for a in range(0, len(te), 40000):
    c = v2.add_indicators(te.iloc[a:a + 40000], A, w2v=False)
    parts.append(c[['stu_V', 'stu_A', 's6_excl', 'nproc_lang', 'nproc_aligned']])
    log(f'indicators {a + len(c)}')
ind = pd.concat(parts); te[list(ind.columns)] = ind.values
S = v2.Scorer(A)
sc = S.raw_scores(te)
te['v2_V'], te['v2_A'] = sc['V'], sc['A']
ev = pd.read_parquet(f'{D}/eval_rows.parquet')
TF = [c for c in ev.columns if c.startswith(('tfidf_svd_', 'char_tfidf_svd_'))]
V2S = ['stu_V', 'stu_A', 's6_excl', 'nproc_aligned', 'w2v_V', 'v2_V', 'v2_A', 'U1_V', 'U1_A']
V2I = V2S + [c for c in ev.columns if c.startswith(('lx_', 'r_'))]
COLS = PROV + TF + V2I
out = te[['id', 'source']].copy()
out[COLS] = te[COLS].astype(np.float32).values
out.to_parquet(f'{D}/full_base.parquet')
log(f'wrote full_base {out.shape}')
# reproduction check on the mock rows
m = ev[ev.part == 'test'][['id'] + COLS].merge(out, on='id', suffixes=('_ev', ''))
diff = {c: np.nanmax(np.abs(m[c + '_ev'].values.astype(float) - m[c].values.astype(float))) for c in COLS}
bad = {c: d for c, d in diff.items() if d > 1e-3}
log(f'mock rows matched {len(m)}; max abs diff {max(diff.values()):.2e}; columns off by >1e-3: {bad}')
