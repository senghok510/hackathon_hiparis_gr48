"""Score full-test prediction files under the known-moment protocol: each file is mapped affinely onto the known
moments over ALL 372,812 test ids (as a submission would be), then Lin's CCC on the 3,728 rescaled-mock rows.
Also: as-is CCC (file's own scale), Pearson, and a Gaussian-shape variant (ranks -> normal -> known moments).
usage: python known_files.py file1.csv [file2.csv ...]"""
import sys; sys.path.insert(0, '/home/nucrow/W/HiParis/Hickathon/work/ssl')
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from scipy.special import ndtri
from evalkit import ccc, known, TARGET, RESCALED
mock = pd.read_csv(RESCALED)
srcmap = pd.read_parquet('/home/nucrow/W/HiParis/Hickathon/work/ssl/data/test_feats.parquet', columns=['id', 'source'])
cols = {'V': 'valence_chunks_weighted_mean', 'A': 'arousal_chunks_weighted_mean'}
for f in sys.argv[1:]:
    p = pd.read_csv(f)
    assert len(p) == 372812 and p.id.is_unique, (f, len(p))
    m = mock.merge(p, on='id', suffixes=('_y', '')).merge(srcmap, on='id')
    out = []
    for t, c in cols.items():
        k = known(p[c].values, t)                       # full-test affine map
        g = known(ndtri((rankdata(p[c].values) - .5) / len(p)), t)
        kk = pd.Series(k, index=p.id); gg = pd.Series(g, index=p.id)
        y = m[c + '_y'].values
        r = ccc(kk.loc[m.id].values, y)
        per = ' '.join(f'{s[:3]} {ccc(kk.loc[m.id].values[m.source == s], y[m.source == s]):.3f}' for s in sorted(m.source.unique()))
        out.append(f'{t}: known {r:.3f} (gauss {ccc(gg.loc[m.id].values, y):.3f}; as-is {ccc(m[c].values, y):.3f}; '
                   f'pearson {np.corrcoef(m[c], y)[0, 1]:.3f}; sp {spearmanr(m[c], y)[0]:.3f}) [{per}]')
    print(f'{f.split("/")[-1]}\n   ' + '\n   '.join(out))
