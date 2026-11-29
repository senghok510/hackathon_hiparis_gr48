"""Score a latent/representation parquet (id + columns) with the shared protocol.
usage: python latent_eval.py <parquet> <outname> [group prefixes...]   (prefix 'pca32_' etc.)
For every group: ridge probe on the latent alone, latent + raw214, latent + baseline (raw214+tfidf128+v2).
Columns named tok_* / *_rec_* are also scored zero-shot (a priori signs in ZS)."""
import sys; sys.path.insert(0, '/home/nucrow/W/HiParis/Hickathon/work/ssl')
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from evalkit import *

path, outname, *groups = sys.argv[1:]
df = load()
L = df[['id']].merge(pd.read_parquet(path), on='id', how='left')
assert L.iloc[:, 1].notna().mean() > 0.99, 'ids do not match'
meta = {'id', 'part', 'source', 'V', 'A', 'clean_text', 'date'}
PROV = [c for c in pd.read_parquet(f'{D}/test_feats.parquet').columns if c not in meta]
TF = [c for c in df.columns if c.startswith(('tfidf_svd_', 'char_tfidf_svd_'))]
V2I = ['stu_V', 'stu_A', 's6_excl', 'nproc_aligned', 'w2v_V', 'v2_V', 'v2_A', 'U1_V', 'U1_A'] + \
      [c for c in df.columns if c.startswith(('lx_', 'r_'))]
ZS = {'tok_pexcl': ('A', +1), 'tok_pexcl_sum': ('A', +1), 'tok_pq': ('A', +1), 'tok_pell': ('A', +1),
      'tok_cV': ('V', +1), 'tok_cA': ('A', +1), 'tok_cD': ('V', +1)}
te = df.part.values == 'test'
srcs = sorted(df.source.unique())
lines = [f'### {path}']
zc = [c for c in L.columns if c in ZS or '_rec_' in c]
if zc:
    lines.append('zero-shot (Spearman on mock test; all, ' + ', '.join(srcs) + '; known-moment CCC linear / gaussian shape)')
for c in zc:
    targets = [ZS[c]] if c in ZS else [('V', -1 if 'neg' in c else +1), ('A', +1)] if 'nrc_V' in c or 'extreme' in c else [('A', +1)]
    for t, s in targets:
        sc = s * L[c].values
        z = zeroshot(sc, df, t, ns=(200,))
        per = ' '.join(f'{spearmanr(sc[te & (df.source == q)], df[t][te & (df.source == q)])[0]:6.3f}' for q in srcs)
        lines.append(f'  {c:48s} {t} {z["spearman"]:6.3f} | {per} | ccc {z["ccc"]:.3f} g {z["ccc_gauss"]:.3f}')
print('\n'.join(lines), flush=True)
base = df[PROV + TF + V2I].values
for g in groups:
    cols = [c for c in L.columns if c.startswith(g)]
    Xg = L[cols].values
    for name, X in [(f'{g}* ({len(cols)}) alone', Xg), (f'{g}* + raw214', np.c_[Xg, df[PROV].values]),
                    (f'{g}* + baseline', np.c_[Xg, base])]:
        lines.append(fmt_probe(name, probe(X, df))); print(lines[-1], flush=True)
open(f'/home/nucrow/W/HiParis/Hickathon/work/ssl/results_{outname}.txt', 'w').write('\n'.join(lines) + '\n')
