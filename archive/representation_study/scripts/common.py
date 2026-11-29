"""Shared helpers: target moments, rescaling, CCC, eval sets, ridge probes."""
import numpy as np, pandas as pd, json, os, time
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

ROOT = '/workspace/va'
MOM = {'V': (0.485, 0.081), 'A': (0.518, 0.079)}
RES = f'{ROOT}/results/results.jsonl'


def rescale(p, k):
    p = np.asarray(p, np.float64)
    s = p.std()
    z = (p - p.mean()) / (s if s > 0 else 1.0)
    return MOM[k][0] + MOM[k][1] * z


def ccc(x, y):
    x = np.asarray(x, np.float64); y = np.asarray(y, np.float64)
    mx, my = x.mean(), y.mean(); vx, vy = x.var(), y.var()
    cov = ((x - mx) * (y - my)).mean()
    return 2 * cov / (vx + vy + (mx - my) ** 2)


_EVAL = None
def eval_set():
    """mock, rescaled (3728 test rows): columns id, V, A."""
    global _EVAL
    if _EVAL is None:
        e = pd.read_csv(f'{ROOT}/data/y_test_1pct_mock_rescaled.csv')
        _EVAL = e.rename(columns={'valence_chunks_weighted_mean': 'V', 'arousal_chunks_weighted_mean': 'A'})
    return _EVAL


_EVAL2 = None
def eval2_set():
    """Independent check set: 10k proxy-scored test rows (disjoint from the mock), proxy linearly rescaled to known moments."""
    global _EVAL2
    if _EVAL2 is None:
        s = pd.read_csv(f'{ROOT}/data/sample_x_test_with_proxy.csv', usecols=['id', 'proxy_valence', 'proxy_arousal'])
        s = s[~s.id.isin(set(manual().id))]  # 7 rows overlap the manual labels -> drop (note: these 10k rows are TRAIN-split rows)
        _EVAL2 = pd.DataFrame({'id': s.id.values, 'V': rescale(s.proxy_valence.values, 'V'), 'A': rescale(s.proxy_arousal.values, 'A')})
    return _EVAL2


def eval_ids():
    return np.concatenate([eval_set().id.values, eval2_set().id.values])


_MAN = None
def manual():
    global _MAN
    if _MAN is None:
        m = pd.read_csv(f'{ROOT}/data/manual_V_A_annotation.csv')
        _MAN = m.rename(columns={'valence': 'V', 'arousal': 'A'})
    return _MAN


def score(ids, pV, pA, name=None, extra=None, quiet=False):
    """Rescale predictions to known moments and compute CCC vs the rescaled mock.
    ids/pV/pA can cover any superset of eval ids."""
    e = eval_set()
    p = pd.DataFrame({'id': np.asarray(ids), 'pV': np.asarray(pV), 'pA': np.asarray(pA)})
    m = e.merge(p, on='id', how='inner')
    assert len(m) == len(e), f'missing eval ids: {len(e) - len(m)}'
    out = {}
    for k in 'VA':
        q = rescale(m['p' + k].values, k)
        out['ccc_' + k] = ccc(q, m[k].values)
        out['r_' + k] = np.corrcoef(m['p' + k].values, m[k].values)[0, 1]
    out['ccc_mean'] = (out['ccc_V'] + out['ccc_A']) / 2
    m2 = eval2_set().merge(p, on='id', how='inner')
    if len(m2) == len(eval2_set()):
        for k in 'VA': out['ccc2_' + k] = ccc(rescale(m2['p' + k].values, k), m2[k].values)
        out['ccc2_mean'] = (out['ccc2_V'] + out['ccc2_A']) / 2
    if name:
        rec = {'name': name, **{k: round(float(v), 4) for k, v in out.items()}, 'time': time.strftime('%H:%M:%S')}
        if extra: rec.update(extra)
        os.makedirs(os.path.dirname(RES), exist_ok=True)
        with open(RES, 'a') as f: f.write(json.dumps(rec) + '\n')
        if not quiet:
            s2 = f"  | 10k: V={out['ccc2_V']:.4f} A={out['ccc2_A']:.4f} mean={out['ccc2_mean']:.4f}" if 'ccc2_mean' in out else ''
            print(f"{name:60s} V={out['ccc_V']:.4f} A={out['ccc_A']:.4f} mean={out['ccc_mean']:.4f}{s2}", flush=True)
    return out


def standardize(Xtr, *Xs):
    mu = Xtr.mean(0); sd = Xtr.std(0); sd[sd < 1e-8] = 1
    return [(Xtr - mu) / sd] + [(X - mu) / sd for X in Xs]


def ridge_cv_alpha(X, y, alphas=(0.1, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000), folds=5, seed=0):
    """Pick ridge alpha by K-fold CV Pearson r on (X, y). X already standardized."""
    kf = KFold(folds, shuffle=True, random_state=seed)
    best = None
    for a in alphas:
        pr = np.zeros(len(y))
        for tr, va in kf.split(X):
            pr[va] = Ridge(alpha=a).fit(X[tr], y[tr]).predict(X[va])
        r = np.corrcoef(pr, y)[0, 1]
        if best is None or r > best[1]: best = (a, r)
    return best


def probe_manual(F, ids, name, extra=None, alphas=None, quiet=False):
    """Ridge probe trained on the 622 manual labels, evaluated on mock.
    F: (N, d) features aligned with ids (must include manual + eval ids)."""
    man = manual(); e = eval_set()
    pos = pd.Series(np.arange(len(ids)), index=ids)
    eid = eval_ids() if pd.Index(eval2_set().id).isin(pos.index).all() else e.id.values
    Xm = F[pos[man.id].values].astype(np.float64); Xe = F[pos[eid].values].astype(np.float64)
    Xm, Xe = standardize(Xm, Xe)
    preds = {}; info = {}
    for k in 'VA':
        a, rcv = ridge_cv_alpha(Xm, man[k].values, **({'alphas': alphas} if alphas else {}))
        preds[k] = Ridge(alpha=a).fit(Xm, man[k].values).predict(Xe)
        info[f'alpha_{k}'] = a; info[f'cvr_{k}'] = round(float(rcv), 4)
    return score(eid, preds['V'], preds['A'], name=name, extra={**info, **(extra or {}), 'protocol': 'manual622'}, quiet=quiet), preds


def probe_proxy(F, ids, name, n=300, reps=20, extra=None, quiet=False):
    """Representation-quality protocol: ridge on n random proxy-mock rows, CCC on the rest; mean over reps."""
    e = eval_set()
    pos = pd.Series(np.arange(len(ids)), index=ids)
    X = F[pos[e.id].values].astype(np.float64)
    rng = np.random.default_rng(0); res = {'V': [], 'A': []}
    for r in range(reps):
        idx = rng.permutation(len(e)); tr, te = idx[:n], idx[n:]
        Xtr, Xte = standardize(X[tr], X[te])
        for k in 'VA':
            y = e[k].values
            a, _ = ridge_cv_alpha(Xtr, y[tr], alphas=(1, 10, 100, 1000, 10000), folds=4)
            p = Ridge(alpha=a).fit(Xtr, y[tr]).predict(Xte)
            res[k].append(ccc(rescale(p, k), y[te]))
    out = {'ccc_V': float(np.mean(res['V'])), 'ccc_A': float(np.mean(res['A']))}
    out['ccc_mean'] = (out['ccc_V'] + out['ccc_A']) / 2
    rec = {'name': name, **{k: round(v, 4) for k, v in out.items()}, 'protocol': f'proxy{n}', 'time': time.strftime('%H:%M:%S'), **(extra or {})}
    with open(RES, 'a') as f: f.write(json.dumps(rec) + '\n')
    if not quiet:
        print(f"{name + ' [proxy' + str(n) + ']':60s} V={out['ccc_V']:.4f} A={out['ccc_A']:.4f} mean={out['ccc_mean']:.4f}", flush=True)
    return out


def families(cols):
    fam = {}
    for c in cols:
        if c == 'id': continue
        if c.startswith('nrc_'): f = 'B'
        elif c.startswith('glove_mean_'): f = 'D'
        elif c.startswith('char_tfidf_svd_'): f = 'I'
        elif c.startswith('tfidf_svd_'): f = 'E'
        elif c.startswith('native_'): f = 'F'
        elif c.startswith('en_'): f = 'G'
        elif c.startswith('ctx_'): f = 'H'
        else: f = 'A'
        fam.setdefault(f, []).append(c)
    return fam


_FE = None
def load_feats():
    global _FE
    if _FE is None:
        _FE = pd.read_parquet(f'{ROOT}/feat/feats.parquet')
    return _FE


def load_meta():
    return pd.read_parquet(f'{ROOT}/feat/meta.parquet')


def subset_rows():
    """Row indices (into feats/meta order) needed downstream: all test rows + manual rows + 10k proxy check rows."""
    m = load_meta()
    keep = (m.split == 'test').values | m.id.isin(set(manual().id)).values | m.id.isin(set(eval2_set().id)).values
    return np.where(keep)[0]
