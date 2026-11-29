import sys; sys.path.insert(0, '/home/nucrow/W/HiParis/Hickathon/work/ssl')
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from evalkit import *

df = load()
P = df[['id']].merge(pd.read_parquet(f'{D}/pretext_preds.parquet'), on='id', how='left')
PT = [c for c in P.columns if c != 'id']
SIGN = {  # a priori direction of each pretext output for (V, A); 0 = not used for that target
    'excl': (0, +1), 'quest': (-1, +1), 'nrcV': (+1, 0), 'nrcA': (0, +1), 'extneg': (-1, +1),
    'negation': (-1, +1), 'interrupt': (0, +1)}
meta = {'id', 'part', 'source', 'V', 'A', 'clean_text', 'date'}
PROV = [c for c in pd.read_parquet(f'{D}/test_feats.parquet').columns if c not in meta]
TF = [c for c in df.columns if c.startswith(('tfidf_svd_', 'char_tfidf_svd_'))]
V2I = ['stu_V', 'stu_A', 's6_excl', 'nproc_aligned', 'w2v_V', 'v2_V', 'v2_A', 'U1_V', 'U1_A'] + \
      [c for c in df.columns if c.startswith(('lx_', 'r_'))]
te = df.part.values == 'test'
lines = ['== zero-shot: pretext output used directly as the score (a priori sign); Spearman on mock test',
         f'{"pretext output":28s} {"tgt":3s} {"all":>6s} ' + ' '.join(f'{s[:6]:>7s}' for s in sorted(df.source.unique()))
         + '   ccc  gauss | raw target feature for comparison: all  by source']
for c in PT:
    key = c.split('_')[0]
    sv, sa = SIGN[key]
    for t, s in (('V', sv), ('A', sa)):
        if s == 0: continue
        sc = s * P[c].values
        z = zeroshot(sc, df, t, ns=(200,))
        per = ' '.join(f'{spearmanr(sc[te & (df.source == q)], df[t][te & (df.source == q)])[0]:7.3f}' for q in sorted(df.source.unique()))
        lines.append(f'{c:28s} {t:3s} {z["spearman"]:6.3f} {per}   {z["ccc"]:.3f} {z["ccc_gauss"]:.3f}')
print('\n'.join(lines), flush=True)
lines.append('\n== ridge probes (CCC on mock test, n=100/200/400/1000)')
base = df[PROV + TF + V2I].values
for name, X in [('pretext outputs only', P[PT].values),
                ('raw214 + pretext', np.c_[df[PROV].values, P[PT].values]),
                ('raw214+tfidf+v2 (baseline)', base),
                ('raw214+tfidf+v2 + pretext', np.c_[base, P[PT].values])]:
    lines.append(fmt_probe(name, probe(X, df))); print(lines[-1], flush=True)
open('/home/nucrow/W/HiParis/Hickathon/work/ssl/results_pretext.txt', 'w').write('\n'.join(lines) + '\n')
