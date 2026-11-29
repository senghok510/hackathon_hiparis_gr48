"""Probe variants on rank-gauss ALL (+ token features): kernel ridge, PLS, spline expansion, kNN label propagation,
pseudo-label distillation (ridge teacher on 622 -> MLP student on all unlabeled rows), co-training of content/style views."""
import sys; sys.path.insert(0, '/workspace/va/scripts')
from common import *
from sklearn.kernel_ridge import KernelRidge
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
import torch, torch.nn as nn
X = np.load(f'{ROOT}/feat/X_rankgauss.npy').astype(np.float32)
meta = load_meta(); ids = meta.id.values; man = manual(); e = eval_set()
pos = pd.Series(np.arange(len(ids)), index=ids); mi = pos[man.id].values; ei = pos[e.id].values
S = np.load(f'{ROOT}/feat/sif300_a0.001.npy').astype(np.float32)
lf = pd.read_parquet(f'{ROOT}/feat/lexind_feats.parquet').drop(columns=['id']).values.astype(np.float32)
lf = (lf - lf.mean(0)) / (lf.std(0) + 1e-6)

def cv_pick(fit_pred, Xm, y, grid, folds=5):
    best = None
    for g in grid:
        pr = np.zeros(len(y))
        for tr, va in KFold(folds, shuffle=True, random_state=0).split(Xm):
            pr[va] = fit_pred(g, Xm[tr], y[tr], Xm[va])
        r = np.corrcoef(pr, y)[0, 1]
        if best is None or r > best[1]: best = (g, r)
    return best

def run(name, F, fit_pred, grid):
    Xm, Xe = standardize(F[mi].astype(np.float64), F[ei].astype(np.float64))
    pr = {}; info = {}
    for k in 'VA':
        g, r = cv_pick(fit_pred, Xm, man[k].values, grid)
        pr[k] = fit_pred(g, Xm, man[k].values, Xe); info[f'hp_{k}'] = str(g); info[f'cvr_{k}'] = round(float(r), 4)
    return score(e.id.values, pr['V'], pr['A'], name, extra={**info, 'protocol': 'manual622'}), pr

ridge = lambda a, A, y, B: Ridge(alpha=a).fit(A, y).predict(B)
def krr(g, A, y, B):
    a, gam = g; return KernelRidge(alpha=a, kernel='rbf', gamma=gam / A.shape[1]).fit(A, y).predict(B)
def pls(n, A, y, B): return PLSRegression(n, scale=False).fit(A, y).predict(B).ravel()

base = X
run('ridge-manual ALLrg (re-run)', base, ridge, [10, 30, 100, 300, 1000, 3000, 10000])
run('kernel-ridge RBF ALLrg', base, krr, [(a, g) for a in [0.1, 0.3, 1, 3] for g in [0.1, 0.3, 1]])
run('PLS ALLrg', base, pls, [2, 4, 6, 8, 12, 16])
XS = np.hstack([X, S, lf])
run('ridge-manual ALLrg + sif300 + lexind', XS, ridge, [30, 100, 300, 1000, 3000, 10000, 30000])
run('kernel-ridge RBF ALLrg + sif300 + lexind', XS, krr, [(a, g) for a in [0.1, 0.3, 1, 3] for g in [0.1, 0.3, 1]])
# ---- pseudo-label distillation: ridge teacher (622) -> MLP student trained on all rows (unlabeled) with teacher targets
def distill(F, name, epochs=4):
    Fm, Fa = standardize(F[mi].astype(np.float64), F.astype(np.float64))
    T = np.zeros((len(F), 2), np.float32)
    for j, k in enumerate('VA'):
        a, _ = ridge_cv_alpha(Fm, man[k].values)
        T[:, j] = Ridge(alpha=a).fit(Fm, man[k].values).predict(Fa)
    Tn = (T - T.mean(0)) / T.std(0)
    dev = 'cuda'; Xg = torch.tensor(Fa.astype(np.float32), device=dev); Yg = torch.tensor(Tn, device=dev)
    net = nn.Sequential(nn.Linear(F.shape[1], 512), nn.GELU(), nn.Dropout(0.2), nn.Linear(512, 256), nn.GELU(), nn.Linear(256, 2)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    tr = torch.tensor(np.setdiff1d(np.arange(len(F)), ei), device=dev)  # never train on eval rows
    for ep in range(epochs):
        perm = tr[torch.randperm(len(tr), device=dev)]
        for b in range(0, len(perm), 4096):
            j = perm[b:b + 4096]; loss = ((net(Xg[j]) - Yg[j]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad(): P = net(Xg[torch.tensor(ei, device=dev)]).cpu().numpy()
    score(e.id.values, P[:, 0], P[:, 1], f'distilled MLP student ({name})')
    score(e.id.values, T[ei, 0], T[ei, 1], f'  teacher ridge ({name})')
distill(X, 'ALLrg'); distill(XS, 'ALLrg+sif+lexind')
# ---- co-training: content view (D,E,I,sif,lexind,B) vs style view (A,F,G,H); each view's ridge pseudo-labels
fe_cols = [c for c in load_feats().columns if c != 'id']; fam = families(['id'] + fe_cols)
ci = lambda fs: [fe_cols.index(c) for f in fs for c in fam[f]]
Vc = np.hstack([X[:, ci('BDEI')], S, lf]); Vs = X[:, ci('AFGH')]
for nm, Fv in [('content view', Vc), ('style view', Vs)]:
    run(f'ridge-manual {nm}', Fv, ridge, [10, 30, 100, 300, 1000, 3000, 10000, 30000])
# kNN label propagation in SIF space: smooth teacher predictions over neighbours (transductive on eval rows)
