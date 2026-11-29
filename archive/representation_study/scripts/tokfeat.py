"""Token-derived features: verify D, SIF embeddings, lexicon-induced VAD (GloVe -> NRC regression)."""
import sys; sys.path.insert(0, '/workspace/va/scripts')
from common import *
from toklib import *
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_predict
t0 = time.time()
tok, off, rowid = load_tok(); voc = vocab(); L = letter_mask()
fe = load_feats()
assert (fe.id.values == rowid).all()
g50 = glove(50)
m50, _ = segment_mean(g50, keep=L)
D = fe[[f'glove_mean_{i:02d}' for i in range(50)]].values
meta = load_meta()
for s in meta.source.unique():
    ix = (meta.source == s).values
    err = np.abs(m50[ix] - D[ix]).max(1)
    print(f'verify D {s}: exact(<1e-4) {np.mean(err < 1e-4):.4f}', flush=True)
cnt = token_counts(); p = cnt / cnt.sum()
np.save(f'{ROOT}/feat/vocab_counts.npy', cnt)
g300 = glove(300)
out = {}
# SIF weights
for a in [1e-3, 1e-4]:
    w = a / (a + p)
    for dim, G in [(50, g50), (300, g300)]:
        S, _ = segment_mean(G, w=w, keep=L)
        rng = np.random.default_rng(0); smp = rng.choice(len(S), 200000, replace=False)
        u = np.linalg.svd(S[smp] - 0, full_matrices=False)[2][0]
        S = S - (S @ u)[:, None] * u[None]
        np.save(f'{ROOT}/feat/sif{dim}_a{a:g}.npy', S.astype(np.float16)); print('sif', dim, a, time.time() - t0, flush=True)
m300, _ = segment_mean(g300, keep=L); np.save(f'{ROOT}/feat/mean300.npy', m300.astype(np.float16))
# ---- lexicon induction
lex = {}
with open('/workspace/hick/ext/nrc_v2/NRC-VAD-Lexicon-v2.1/NRC-VAD-Lexicon-v2.1.txt', encoding='utf8') as f:
    next(f)
    for line in f:
        t, *v = line.rstrip('\n').split('\t')
        if ' ' not in t: lex[t] = [(float(x) + 1) / 2 for x in v]
w2i = {w: i for i, w in enumerate(voc)}
idx = np.array([w2i[t] for t in lex if t in w2i]); Y = np.array([lex[voc[i]] for i in idx])
print('nrc unigrams', len(lex), 'in glove', len(idx))
np.save(f'{ROOT}/feat/nrc_vocab_idx.npy', idx); np.save(f'{ROOT}/feat/nrc_vocab_vad.npy', Y.astype(np.float32))
import torch, torch.nn as nn
def mlp_fit(X, Y, Xall, epochs=60, seed=0):
    torch.manual_seed(seed)
    X = torch.tensor(X, device='cuda'); Y = torch.tensor(Y, dtype=torch.float32, device='cuda')
    net = nn.Sequential(nn.Linear(X.shape[1], 512), nn.GELU(), nn.Dropout(0.2), nn.Linear(512, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, Y.shape[1])).cuda()
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    for ep in range(epochs):
        perm = torch.randperm(len(X), device='cuda')
        for b in range(0, len(X), 256):
            j = perm[b:b + 256]; loss = ((net(X[j]) - Y[j]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad(): return np.concatenate([net(torch.tensor(Xall[i:i + 100000], device='cuda')).cpu().numpy() for i in range(0, len(Xall), 100000)])
from sklearn.model_selection import KFold
X = g300[idx]
oof = np.zeros_like(Y)
for tr, va in KFold(5, shuffle=True, random_state=0).split(X):
    oof[va] = mlp_fit(X[tr], Y[tr], X[va])
print('lexicon induction MLP word-level CV r (V,A,D):', [round(np.corrcoef(oof[:, j], Y[:, j])[0, 1], 3) for j in range(3)], flush=True)
Pall = mlp_fit(X, Y, g300)
# hybrid: true NRC where known (oof would leak nothing at text level; use true values), induced elsewhere
H = Pall.copy(); H[idx] = Y
np.save(f'{ROOT}/feat/lexind_vad.npy', Pall.astype(np.float32)); np.save(f'{ROOT}/feat/lexhyb_vad.npy', H.astype(np.float32))
feats = {}
for nm, T in [('ind', Pall), ('hyb', H)]:
    Mn, _ = segment_mean(T, keep=L)
    feats.update({f'{nm}_{d}_mean': Mn[:, j] for j, d in enumerate('VAD')})
    # emphasis-weighted: weight by squared deviation from 0.5 (emotional words count more)
    for j, d in enumerate('VAD'):
        wdev = (T[:, j] - 0.5) ** 2
        Mw, _ = segment_mean(T[:, j:j + 1], w=wdev + 1e-3, keep=L)
        feats[f'{nm}_{d}_devw'] = Mw[:, 0]
    # sif-weighted
    w = 1e-3 / (1e-3 + p)
    Ms, _ = segment_mean(T, w=w, keep=L)
    feats.update({f'{nm}_{d}_sif': Ms[:, j] for j, d in enumerate('VAD')})
    print(nm, 'done', time.time() - t0, flush=True)
lf = pd.DataFrame(feats); lf.insert(0, 'id', rowid); lf.to_parquet(f'{ROOT}/feat/lexind_feats.parquet')
ids = rowid
for c in ['ind', 'hyb']:
    for v in ['mean', 'devw', 'sif']:
        score(ids, lf[f'{c}_V_{v}'], lf[f'{c}_A_{v}'], f'zeroshot lexicon-induced {c} {v}')
print('done', time.time() - t0)
