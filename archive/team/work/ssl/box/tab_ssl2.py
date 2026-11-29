"""[tab_ssl2: retrain of SCARF-64 / AE-32 / PCA-32 with the 622 manual rows also held out; latents for eval + manual rows]
Category 2 (tabular): unsupervised latents from the 214 provided + 128 rebuilt TF-IDF/SVD + our lx_/r_ features.
No labels. Trained on deduplicated TRAIN rows minus the proxy eval ids; latents written for the eval rows.
Methods: PCA, AE, DAE (swap noise + mask prediction, VIME-style), SCARF (contrastive), FMAE (whole feature families
masked at random and reconstructed from the rest = feature-as-target across all families at once).
"""
import sys, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.preprocessing import QuantileTransformer
from sklearn.decomposition import PCA
S = '/workspace/hick/ssl'; TR = '/workspace/hick/tr'
dev = 'cuda'; torch.manual_seed(0)
t0 = time.time()
ev = pd.read_parquet(f'{S}/eval_rows.parquet', columns=['id', 'part'])
evid = set(ev.id) | set(pd.read_parquet('/workspace/hick/manual_ids.parquet').id)   # eval + manual rows held out
tr = pd.read_parquet(f'{S}/train_feats.parquet'); te = pd.read_parquet(f'{S}/test_feats.parquet')
lx = pd.concat([pd.read_parquet(f'{S}/lx_train.parquet'), pd.read_parquet(f'{S}/lx_test.parquet')])
lx = lx[[c for c in lx.columns if c.startswith(('lx_', 'r_')) or c == 'id']]
X = pd.concat([tr, te]).merge(lx, on='id', how='left')
for fam in ('word', 'char'):
    X = X.merge(pd.read_parquet(f'{TR}/svd_{fam}.parquet'), on='id', how='left')
COLS = [c for c in X.columns if c not in ('id', 'source', 'date')]
COLS = [c for c in COLS if X[c].iloc[:869896].notna().mean() > 0.5 and X[c].nunique() > 1]
print('cols', len(COLS), f'{time.time()-t0:.0f}s', flush=True)
is_train = X.id.values < 869896
# dedup train rows on the full feature vector (identical texts give identical features)
h = pd.util.hash_pandas_object(X[COLS].round(5), index=False).values
fit_rows = np.flatnonzero(is_train & ~X.id.isin(evid).values & ~pd.Series(h).duplicated().values)
ev_rows = X.reset_index(drop=True).index[X.id.isin(evid).values]
A = X[COLS].values.astype(np.float32)
A = np.where(np.isfinite(A), A, np.nan)
med = np.nanmedian(A[fit_rows[:200000]], 0); A = np.where(np.isnan(A), med, A)
qt = QuantileTransformer(n_quantiles=2000, output_distribution='normal', subsample=300000, random_state=0).fit(A[fit_rows])
Z = np.nan_to_num(np.clip(qt.transform(A), -5, 5)).astype(np.float32)
Z = (Z - Z[fit_rows].mean(0)) / (Z[fit_rows].std(0) + 1e-6)
Zf = torch.from_numpy(Z[fit_rows]).to(dev); Ze = torch.from_numpy(Z[ev_rows]).to(dev)
ev_ids = X.id.values[ev_rows]
print('fit rows', len(fit_rows), 'eval rows', len(ev_rows), f'{time.time()-t0:.0f}s', flush=True)
P = len(COLS)
PUNCT = ('exclamation', 'question', 'punctuation', 'ellipsis', 'period', 'comma', 'semicolon', 'colon', 'dash',
         'quotation', 'parenthesis', 'interruption', 'applause', 'laughter', 'bracket', 'quote_character', 'end_',
         'r_excl', 'r_quest', 'r_short_excl')
def fam(c):
    if any(p in c for p in PUNCT): return 'punct'
    for pre in ('nrc_', 'glove_', 'native_', 'en_', 'ctx_', 'tfidf_svd_', 'char_tfidf_svd_', 'lx_', 'r_'):
        if c.startswith(pre): return pre
    return 'basic'
fams = sorted(set(map(fam, COLS))); FID = torch.tensor([fams.index(fam(c)) for c in COLS], device=dev)
print('families', {f: sum(fam(c) == f for c in COLS) for f in fams}, flush=True)
out = {'id': ev_ids}

def mlp(i, hs, o):
    L = []
    for hh in hs: L += [nn.Linear(i, hh), nn.BatchNorm1d(hh), nn.GELU()]; i = hh
    return nn.Sequential(*L, nn.Linear(i, o))

def swap(x, p):
    m = torch.rand_like(x) < p
    perm = torch.randint(0, len(Zf), (x.shape[0],), device=dev)
    shuffled = Zf[perm]
    # column-wise independent swap: draw a different row per column
    idx = torch.randint(0, len(Zf), x.shape, device=dev)
    xs = Zf[idx, torch.arange(x.shape[1], device=dev)[None].expand_as(idx)]
    return torch.where(m, xs, x), m.float()

def train(kind, k, epochs=12, bs=2048, lr=2e-3):
    extra = len(fams) if kind == 'fmae' else 0
    enc = mlp(P + extra, [512, 256], k).to(dev)
    dec = mlp(k, [256, 512], P * (2 if kind == 'dae' else 1)).to(dev)
    proj = mlp(k, [256], 128).to(dev) if kind == 'scarf' else None
    params = list(enc.parameters()) + list(dec.parameters()) + (list(proj.parameters()) if proj else [])
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-5)
    n = len(Zf); steps = epochs * (n // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    for st in range(steps):
        x = Zf[torch.randint(0, n, (bs,), device=dev)]
        if kind == 'ae':
            loss = F.mse_loss(dec(enc(x)), x)
        elif kind == 'dae':
            xc, m = swap(x, 0.3)
            o = dec(enc(xc)); rec, logit = o[:, :P], o[:, P:]
            loss = F.mse_loss(rec, x) + 0.5 * F.binary_cross_entropy_with_logits(logit, m)
        elif kind == 'scarf':
            a, _ = swap(x, 0.4); b, _ = swap(x, 0.4)
            za = F.normalize(proj(enc(a)), dim=1); zb = F.normalize(proj(enc(b)), dim=1)
            lg = za @ zb.T / 0.1; lab = torch.arange(bs, device=dev)
            loss = 0.5 * (F.cross_entropy(lg, lab) + F.cross_entropy(lg.T, lab))
        elif kind == 'fmae':
            fm = (torch.rand(bs, len(fams), device=dev) < 0.35).float()
            cm = fm[:, FID]                                  # 1 = this column's family is hidden
            xin = torch.cat([x * (1 - cm), fm], 1)
            rec = dec(enc(xin))
            w = 1 + 3 * cm                                   # emphasise the hidden families
            loss = ((rec - x) ** 2 * w).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if st % 2000 == 0: print(f'  {kind}{k} step {st}/{steps} loss {loss.item():.4f}', flush=True)
    enc.eval(); dec.eval()
    with torch.no_grad():
        xin = torch.cat([Ze, torch.zeros(len(Ze), extra, device=dev)], 1) if extra else Ze
        lat = torch.cat([enc(xin[i:i + 8192]) for i in range(0, len(xin), 8192)]).cpu().numpy()
        for j in range(k): out[f'{kind}{k}_{j}'] = lat[:, j]
        if kind == 'fmae':   # family-masked reconstructions = cross-family predictions of each hidden family
            for f in ('punct', 'nrc_', 'ctx_'):
                fm = torch.zeros(len(Ze), len(fams), device=dev); fm[:, fams.index(f)] = 1
                cm = fm[:, FID]
                rec = dec(enc(torch.cat([Ze * (1 - cm), fm], 1))).cpu().numpy()
                for c in ('native_exclamation_sentence_fraction', 'exclamation_present', 'question_present',
                          'nrc_V_mean', 'nrc_V_q10', 'nrc_A_mean', 'nrc_A_q90', 'ctx_extreme_negative_fraction',
                          'ctx_high_arousal_fraction'):
                    if fam(c) == f: out[f'fmae{k}_rec_{c}'] = rec[:, COLS.index(c)]
    print(f'{kind}{k} done {time.time()-t0:.0f}s', flush=True)

for k in (32,):
    pca = PCA(k, random_state=0).fit(Z[fit_rows][::3])
    lat = pca.transform(Z[ev_rows])
    for j in range(k): out[f'pca{k}_{j}'] = lat[:, j]
print('pca done', flush=True)
for kind, k in [('scarf', 64), ('ae', 32)]:
    train(kind, k)
    pd.DataFrame(out).to_parquet(f'{S}/tab_latents2.parquet')
print('all done', flush=True)
