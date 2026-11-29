import sys; sys.path.insert(0, '/home/nucrow/W/HiParis/Hickathon/work/ssl')
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
from scipy.special import ndtri
from evalkit import *
df = load()
tok = df[['id']].merge(pd.read_parquet(f'{D}/tokfeat_base.parquet'), on='id', how='left')
tab = df[['id']].merge(pd.read_parquet(f'{D}/tab_latents.parquet'), on='id', how='left')
pre = df[['id']].merge(pd.read_parquet(f'{D}/pretext_preds.parquet'), on='id', how='left')
meta = {'id', 'part', 'source', 'V', 'A', 'clean_text', 'date'}
PROV = [c for c in pd.read_parquet(f'{D}/test_feats.parquet').columns if c not in meta]
TF = [c for c in df.columns if c.startswith(('tfidf_svd_', 'char_tfidf_svd_'))]
V2I = ['stu_V', 'stu_A', 's6_excl', 'nproc_aligned', 'w2v_V', 'v2_V', 'v2_A', 'U1_V', 'U1_A'] + [c for c in df.columns if c.startswith(('lx_', 'r_'))]
base = df[PROV + TF + V2I].values
te = df.part.values == 'test'
srcs = sorted(df.source.unique())
rz = lambda x: ndtri((rankdata(x) - 0.5) / len(x))   # label-free rank-normal transform
lines = ['== label-free combinations (equal-weight rank-normal average; no labels in the score)']
cands = {
    'v2_A (current label-free)': df.v2_A.values,
    'tok_pexcl_sum': tok.tok_pexcl_sum.values,
    'v2_A + tok_pexcl_sum': rz(df.v2_A) + rz(tok.tok_pexcl_sum),
    '2*v2_A + tok_pexcl_sum': 2 * rz(df.v2_A) + rz(tok.tok_pexcl_sum),
    'v2_A + tok_pexcl_sum + tok_pq': rz(df.v2_A) + rz(tok.tok_pexcl_sum) + rz(tok.tok_pq),
    'v2_A + tok_pexcl_sum + tok_cA': rz(df.v2_A) + rz(tok.tok_pexcl_sum) + rz(tok.tok_cA),
}
for k, s in cands.items():
    z = zeroshot(s, df, 'A', ns=(200,))
    per = ' '.join(f'{spearmanr(s[te & (df.source == q)], df.A[te & (df.source == q)])[0]:6.3f}' for q in srcs)
    lines.append(f'A {k:34s} sp {z["spearman"]:.3f} | {per} | ccc {z["ccc"]:.3f} gauss {z["ccc_gauss"]:.3f} oracle {z["ccc_oracle"]:.3f}')
for k, s in {'v2_V (current label-free)': df.v2_V.values, 'v2_V + tok_cV': rz(df.v2_V) + rz(tok.tok_cV),
             '2*v2_V + tok_cV': 2 * rz(df.v2_V) + rz(tok.tok_cV)}.items():
    z = zeroshot(s, df, 'V', ns=(200,))
    per = ' '.join(f'{spearmanr(s[te & (df.source == q)], df.V[te & (df.source == q)])[0]:6.3f}' for q in srcs)
    lines.append(f'V {k:34s} sp {z["spearman"]:.3f} | {per} | ccc {z["ccc"]:.3f} gauss {z["ccc_gauss"]:.3f} oracle {z["ccc_oracle"]:.3f}')
print('\n'.join(lines), flush=True)
TM = tok[[c for c in tok.columns if c.startswith(('tm_', 'tok_'))]].values
SC = tab[[c for c in tab.columns if c.startswith('scarf64_')]].values
AE = tab[[c for c in tab.columns if c.startswith('ae32_')]].values
lines.append('\n== stacked representations, ridge probe CCC (n=100/200/400/1000)')
for name, X in [('baseline', base), ('baseline + tok(tm+tok_)', np.c_[base, TM]),
                ('baseline + tok + scarf64', np.c_[base, TM, SC]),
                ('baseline + tok + scarf64 + ae32 + pretext', np.c_[base, TM, SC, AE, pre.drop(columns='id').values])]:
    lines.append(fmt_probe(name, probe(X, df))); print(lines[-1], flush=True)
lines.append('\n== by parliament, n=400 ridge (CCC within each parliament)')
for name, X in [('baseline', base), ('baseline + tok', np.c_[base, TM])]:
    r = by_source_probe(X, df, n=400)
    lines.append(f'{name:28s} ' + ' '.join(f'{t}:' + ','.join(f'{r[t][s]:.3f}' for s in srcs) for t in 'VA'))
    print(lines[-1], flush=True)
open('/home/nucrow/W/HiParis/Hickathon/work/ssl/results_combo.txt', 'w').write('\n'.join(lines) + '\n')
