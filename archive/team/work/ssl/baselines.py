import sys; sys.path.insert(0, '/home/nucrow/W/HiParis/Hickathon/work/ssl')
import numpy as np, pandas as pd
from evalkit import *

df = load()
meta = {'id', 'part', 'source', 'V', 'A', 'clean_text', 'date'}
prov = [c for c in pd.read_parquet(f'{D}/train_feats.parquet', columns=None).columns[:0]] or None
f = pd.read_parquet(f'{D}/test_feats.parquet').columns
PROV = [c for c in f if c not in meta]
TF = [c for c in df.columns if c.startswith(('tfidf_svd_', 'char_tfidf_svd_'))]
V2I = ['stu_V', 'stu_A', 's6_excl', 'nproc_aligned', 'w2v_V', 'v2_V', 'v2_A', 'U1_V', 'U1_A'] + \
      [c for c in df.columns if c.startswith(('lx_', 'r_'))]
print(len(PROV), len(TF), len(V2I))
lines = ['== zero-shot (label-free scores)']
for k, t in [('v2_V', 'V'), ('stu_V', 'V'), ('nrc_V_mean', 'V'), ('v2_A', 'A'), ('stu_A', 'A'), ('nrc_A_mean', 'A')]:
    r = zeroshot(df[k].values, df, t)
    lines.append(f'{k:14s} {t} sp={r["spearman"]:.3f} ccc={r["ccc"]:.3f} gauss={r["ccc_gauss"]:.3f} shape_n200={r["ccc_shape_n200"]:.3f} oracle={r["ccc_oracle"]:.3f}')
lines.append('== ridge probes, known-moment CCC on rescaled mock test, n = ' + str(NS))
for name, cols in [('raw214', PROV), ('raw214+tfidf128', PROV + TF), ('v2 indicators', V2I),
                   ('raw214+tfidf+v2', PROV + TF + V2I), ('glove50 only', [c for c in PROV if c.startswith('glove')]),
                   ('tfidf128 only', TF)]:
    lines.append(fmt_probe(name, probe(df[cols].values, df)))
    print(lines[-1], flush=True)
print('\n'.join(lines))
open('/home/nucrow/W/HiParis/Hickathon/work/ssl/results_baselines.txt', 'w').write('\n'.join(lines) + '\n')
