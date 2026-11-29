"""Fit chosen probe configs on the 622 manual labels, predict all test rows, score (mock + 10k check), ensemble,
and write a submission CSV rescaled to the known moments over the full test set."""
import sys, json; sys.path.insert(0, '/workspace/va/scripts')
from common import *
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import KFold
meta = load_meta(); sub = subset_rows(); sid = meta.id.values[sub]
man = manual(); pos = pd.Series(np.arange(len(sid)), index=sid); mi = pos[man.id].values
test = (meta.split.values[sub] == 'test')
_B = {}
def block(nm):
    if nm in _B: return _B[nm]
    if nm == 'ALLrg': B = np.load(f'{ROOT}/feat/X_rankgauss.npy')[sub]
    elif nm == 'SIF': B = np.load(f'{ROOT}/feat/sif300_a0.001.npy')[sub]
    elif nm == 'NONLEX': B = np.load(f'{ROOT}/feat/sif300_nonlex.npy')[sub]
    elif nm == 'LEX': B = pd.read_parquet(f'{ROOT}/feat/lexind_feats.parquet').drop(columns=['id']).values[sub]
    elif nm.startswith('PTZ_') or nm.startswith('PTP_'):
        z = np.load(f'{ROOT}/feat/pt_{nm[4:]}.npz'); assert (z['ids'] == sid).all(); B = z['Z' if nm[2] == 'Z' else 'P']
    elif nm.startswith('TOK_'):
        assert (np.load(f'{ROOT}/feat/sub_ids.npy', allow_pickle=True) == sid).all(); B = np.load(f'{ROOT}/feat/tok_{nm[4:]}.npy')
    elif nm == 'SRC': B = pd.get_dummies(meta.source.values[sub]).values.astype(np.float32) * 3.0
    elif nm.startswith('LAT_'): B = np.load(f'{ROOT}/feat/lat_{nm[4:]}.npy')[sub]
    B = B.astype(np.float32)
    if nm != 'SRC': B = (B - B.mean(0)) / (B.std(0) + 1e-6)
    _B[nm] = B; return B

def fit_predict(F, y, model):
    Xm = F[mi]
    kf = KFold(5, shuffle=True, random_state=0)
    if model == 'ridge':
        grid = [10, 30, 100, 300, 1000, 3000, 10000, 30000]; mk = lambda g: Ridge(alpha=g)
    else:
        grid = [(a, g) for a in [0.1, 0.3, 1, 3] for g in [0.1, 0.3, 1]]
        mk = lambda g: KernelRidge(alpha=g[0], kernel='rbf', gamma=g[1] / F.shape[1])
    best = None
    for g in grid:
        pr = np.zeros(len(y))
        for tr, va in kf.split(Xm): pr[va] = mk(g).fit(Xm[tr], y[tr]).predict(Xm[va])
        r = np.corrcoef(pr, y)[0, 1]
        if best is None or r > best[1]: best = (g, r, pr.copy())
    m = mk(best[0]).fit(Xm, y)
    out = np.concatenate([m.predict(F[i:i + 50000]) for i in range(0, len(F), 50000)])
    return out, best

PRED = {}
def run(name, blocks_V, blocks_A=None, model='ridge'):
    blocks_A = blocks_A or blocks_V; res = {}
    for k, bl in [('V', blocks_V), ('A', blocks_A)]:
        F = np.hstack([block(b) for b in bl])
        res[k], best = fit_predict(F, man[k].values.astype(np.float64), model)
    PRED[name] = res
    return score(sid, res['V'], res['A'], name=f'FINAL {name}', extra={'protocol': 'manual622'})

if __name__ == '__main__':
    cfgs = json.load(open(sys.argv[1]))
    for c in cfgs['configs']: run(c['name'], c['V'], c.get('A'), c.get('model', 'ridge'))
    tag = os.path.basename(sys.argv[1]).replace('.json', '')
    np.savez(f'{ROOT}/results/preds_{tag}.npz', ids=sid, **{f'{n}__{k}': PRED[n][k].astype(np.float32) for n in PRED for k in 'VA'})
    for ens in cfgs.get('ensembles', []):
        pv = np.mean([(PRED[n]['V'] - PRED[n]['V'].mean()) / PRED[n]['V'].std() for n in ens['members']], 0)
        pa = np.mean([(PRED[n]['A'] - PRED[n]['A'].mean()) / PRED[n]['A'].std() for n in ens['members']], 0)
        PRED[ens['name']] = {'V': pv, 'A': pa}
        score(sid, pv, pa, name=f"ENSEMBLE {ens['name']}", extra={'protocol': 'manual622', 'members': ens['members']})
    # paired bootstrap vs baseline on mock + 10k check combined (13.7k rows)
    base = cfgs.get('baseline', 'rg')
    ev = pd.concat([eval_set(), eval2_set()], ignore_index=True); ep = pos[ev.id].values
    rng = np.random.default_rng(0); B = 1000; bidx = [rng.integers(0, len(ev), len(ev)) for _ in range(B)]
    def cm(p, k, ix): return np.corrcoef(p[ep][ix], ev[k].values[ix])[0, 1]
    with open(f'{ROOT}/results/bootstrap.txt', 'w') as f:
        for n in PRED:
            if n == base: continue
            d = {k: np.array([cm(PRED[n][k], k, ix) - cm(PRED[base][k], k, ix) for ix in bidx[:300]]) for k in 'VA'}
            dm = (d['V'] + d['A']) / 2
            line = f"{n:22s} vs {base}: dV={d['V'].mean():+.4f}±{d['V'].std():.4f} dA={d['A'].mean():+.4f}±{d['A'].std():.4f} dMean={dm.mean():+.4f} [95% {np.percentile(dm, 2.5):+.4f},{np.percentile(dm, 97.5):+.4f}]"
            print(line, flush=True); f.write(line + '\n')
    subs = cfgs.get('submit'); subs = [subs] if isinstance(subs, str) else (subs or [])
    for best in subs:
        p = PRED[best]; tid = sid[test]
        out = pd.DataFrame({'id': tid, 'valence_chunks_weighted_mean': rescale(p['V'][test], 'V'), 'arousal_chunks_weighted_mean': rescale(p['A'][test], 'A')})
        ref = pd.read_csv(f'{ROOT}/data/y_test_zero.csv', usecols=['id'])
        out = ref.merge(out, on='id', how='left'); assert out.isna().sum().sum() == 0 and len(out) == len(ref)
        out.to_csv(f'{ROOT}/results/submission_{best}.csv', index=False)
        print('submission written', out.shape, out.describe().loc[['mean', 'std']].to_dict())
