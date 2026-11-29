"""Category 2 (tabular): unsupervised latents from all 342 features: PCA, AE, swap-noise DAE, VAE, masked-feature AE,
family-dropout AE. Inputs rank-gauss transformed. Train on deduplicated rows. Latents -> feat/lat_<name>.npy; then probes."""
import sys; sys.path.insert(0, '/workspace/va/scripts')
from common import *
import torch, torch.nn as nn
from sklearn.preprocessing import QuantileTransformer
from sklearn.decomposition import PCA
t0 = time.time()
fe = load_feats(); ids = fe.id.values; fam = families(fe.columns)
cols = [c for c in fe.columns if c != 'id']
X = fe[cols].values.astype(np.float32)
qt = QuantileTransformer(n_quantiles=1000, output_distribution='normal', subsample=300000, random_state=0).fit(X[np.random.default_rng(0).choice(len(X), 300000, replace=False)])
X = np.clip(qt.transform(X), -5, 5).astype(np.float32)
X = (X - X.mean(0)) / (X.std(0) + 1e-6)
np.save(f'{ROOT}/feat/X_rankgauss.npy', X.astype(np.float16))
tx = pd.read_parquet(f'{ROOT}/feat/text.parquet', columns=['text_en'])
uniq = ~tx.text_en.duplicated().values
print('rankgauss done', time.time() - t0, 'unique rows', uniq.sum(), flush=True)
famidx = [np.array([cols.index(c) for c in fam[f]]) for f in sorted(fam)]
ALL = fe[cols].values.astype(np.float32)

def mlp(dims, last_act=False):
    L = []
    for i in range(len(dims) - 1):
        L.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2 or last_act: L += [nn.GELU()]
    return nn.Sequential(*L)

def train_ae(kind, k, epochs=12, bs=2048, lr=1e-3):
    dev = 'cuda'; d = X.shape[1]
    Xg = torch.tensor(X[uniq], device=dev)
    enc = mlp([d, 768, 384, k * (2 if kind == 'vae' else 1)]).to(dev); dec = mlp([k, 384, 768, d]).to(dev)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(dec.parameters()), lr, weight_decay=1e-5)
    n = len(Xg); steps = epochs * (n // bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    fi = [torch.tensor(f, device=dev) for f in famidx]
    for ep in range(epochs):
        perm = torch.randperm(n, device=dev)
        for b in range(0, n - bs + 1, bs):
            x = Xg[perm[b:b + bs]]; xin = x; w = torch.ones_like(x)
            if kind == 'dae':   # swap noise 15%
                m = torch.rand_like(x) < 0.15
                rnd = Xg[torch.randint(0, n, (bs,), device=dev)]
                xin = torch.where(m, rnd, x)
            elif kind == 'mfm':  # mask 30% features to 0, loss on masked
                m = torch.rand_like(x) < 0.3; xin = x.masked_fill(m, 0.); w = 0.25 + m.float()
            elif kind == 'famdrop':  # drop 1-3 whole families, reconstruct all
                m = torch.zeros_like(x, dtype=torch.bool)
                for f in fi:
                    sel = torch.rand(bs, device=dev) < 0.25
                    m[:, f] |= sel[:, None]
                xin = x.masked_fill(m, 0.); w = 0.25 + m.float()
            h = enc(xin)
            if kind == 'vae':
                mu, lv = h[:, :k], h[:, k:].clamp(-8, 8); z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
                rec = ((dec(z) - x) ** 2).sum(1).mean(); kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)).mean()
                loss = (rec + kl) / d
            else:
                loss = (((dec(h) - x) ** 2) * w).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        print(f'  {kind}{k} ep{ep} loss {loss.item():.4f}', flush=True)
    enc.eval()
    with torch.no_grad():
        Xa = torch.tensor(X, device=dev)
        Z = torch.cat([enc(Xa[i:i + 65536])[:, :k] for i in range(0, len(Xa), 65536)]).cpu().numpy()
    return Z

res = {}
pca = PCA(128, random_state=0).fit(X[uniq][np.random.default_rng(1).choice(uniq.sum(), 300000, replace=False)])
Zp = pca.transform(X).astype(np.float32)
for k in [8, 16, 32, 64, 128]:
    probe_manual(Zp[:, :k], ids, f'ridge-manual PCA{k} (rankgauss ALL)'); probe_proxy(Zp[:, :k], ids, f'ridge PCA{k} (rankgauss ALL)')
probe_manual(X, ids, 'ridge-manual ALL rankgauss (no latent)'); probe_proxy(X, ids, 'ridge ALL rankgauss (no latent)')
for kind, k in [('ae', 32), ('ae', 64), ('dae', 64), ('vae', 32), ('mfm', 64), ('famdrop', 64), ('dae', 128), ('famdrop', 128)]:
    Z = train_ae(kind, k); np.save(f'{ROOT}/feat/lat_{kind}{k}.npy', Z.astype(np.float16))
    probe_manual(Z, ids, f'ridge-manual {kind}{k} latent'); probe_proxy(Z, ids, f'ridge {kind}{k} latent')
    probe_manual(np.hstack([X, Z]), ids, f'ridge-manual ALLrg + {kind}{k} latent')
    print(f'{kind}{k} done {time.time() - t0:.0f}s', flush=True)
