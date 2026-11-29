"""Multi-view CCA: shared directions between content (D,E,SIF), style (punctuation/structure), and lexicon (B,H) views."""
import sys; sys.path.insert(0, '/workspace/va/scripts')
from common import *
fe = load_feats(); fam = families(fe.columns); cols = [c for c in fe.columns if c != 'id']
X = np.load(f'{ROOT}/feat/X_rankgauss.npy').astype(np.float32)
meta = load_meta(); ids = meta.id.values; e = eval_set()
pos = pd.Series(np.arange(len(ids)), index=ids); ei = pos[e.id].values
S = np.load(f'{ROOT}/feat/sif300_a0.001.npy').astype(np.float32)
ci = lambda cs: [cols.index(c) for c in cs]
PUNCT = [c for c in cols if any(k in c for k in ['question', 'exclamation', 'punctuation', 'bracket', 'quote', 'parenth', 'ellipsis', 'period', 'comma', 'semicolon', 'colon', 'dash', 'quotation', 'repeated_punct', 'interruption', 'applause', 'laughter', 'sentence', 'uppercase', 'titlecase'])]
views = {'content': np.hstack([X[:, ci(fam['D'] + fam['E'])], S]),
         'style': X[:, ci(PUNCT)],
         'lexicon': X[:, ci(fam['B'] + fam['H'])]}
print({k: v.shape[1] for k, v in views.items()})
rng = np.random.default_rng(0); smp = rng.choice(len(X), 400000, replace=False)
def whitener(V, k=96):
    mu = V[smp].mean(0); U, s, Wt = np.linalg.svd(V[smp] - mu, full_matrices=False)
    k = min(k, V.shape[1]); W = Wt[:k].T / (s[:k] / np.sqrt(len(smp)))
    return lambda A: (A - mu) @ W
Wh = {k: whitener(v) for k, v in views.items()}
Zw = {k: Wh[k](v).astype(np.float32) for k, v in views.items()}
ALLrg = X
for a, b in [('content', 'style'), ('content', 'lexicon'), ('style', 'lexicon')]:
    C = Zw[a][smp].T @ Zw[b][smp] / len(smp)
    U, s, Vt = np.linalg.svd(C)
    k = 32
    Ca = Zw[a] @ U[:, :k]; Cb = Zw[b] @ Vt[:k].T
    print(f'CCA {a}-{b}: top canonical corrs', np.round(s[:8], 3))
    for nm, F in [(f'{a}-side', Ca), (f'{b}-side', Cb), ('sum', Ca + Cb)]:
        rv = np.array([abs(np.corrcoef(F[ei, j], e.V)[0, 1]) for j in range(k)]); ra = np.array([abs(np.corrcoef(F[ei, j], e.A)[0, 1]) for j in range(k)])
        print(f'   {nm}: best single variate |r| with proxy V: #{rv.argmax()} {rv.max():.3f}, A: #{ra.argmax()} {ra.max():.3f}')
        probe_manual(F, ids, f'ridge-manual CCA {a}-{b} {nm} (32)')
        if nm == 'sum':
            probe_proxy(F, ids, f'ridge CCA {a}-{b} {nm} (32)')
            probe_manual(np.hstack([ALLrg, F]), ids, f'ridge-manual ALLrg + CCA {a}-{b} sum')
