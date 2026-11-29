import sys; sys.path.insert(0, '/workspace/va/scripts')
from common import *
fe = load_feats(); meta = load_meta(); e = eval_set(); man = manual()
fam = families(fe.columns)
print({k: len(v) for k, v in fam.items()})
ids = fe.id.values
pos = pd.Series(np.arange(len(ids)), index=ids)
E = fe.iloc[pos[e.id].values]
src = meta.set_index('id').loc[e.id, 'source'].values
print('eval sources', pd.Series(src).value_counts().to_dict())
print('proxy V/A corr', np.corrcoef(e.V, e.A)[0, 1], 'means', e.V.mean(), e.A.mean(), 'sds', e.V.std(), e.A.std())
print('proxy per-source means:\n', pd.DataFrame({'s': src, 'V': e.V.values, 'A': e.A.values}).groupby('s').agg(['mean', 'std']))
mm = man.merge(meta, on='id'); print('manual sources', mm.source.value_counts().to_dict())
print('manual per-source means:\n', mm.groupby('source')[['V', 'A']].agg(['mean', 'std']))
# univariate
cols = [c for c in fe.columns if c != 'id']
U = pd.DataFrame({k: [np.corrcoef(E[c].values, e[k].values)[0, 1] if E[c].std() > 0 else 0 for c in cols] for k in 'VA'}, index=cols)
for k in 'VA':
    print(f'--- top univariate |r| with proxy {k}'); print(U[k].abs().sort_values(ascending=False).head(20).index.map(lambda c: f'{c}: {U.loc[c, k]:+.3f}').tolist())
U.to_csv(f'{ROOT}/results/univariate_proxy.csv')
# zero-shot lexicon heuristics
score(ids, fe.nrc_V_mean, fe.nrc_A_mean, 'zeroshot nrc_V_mean / nrc_A_mean')
score(ids, fe.nrc_V_median, fe.nrc_A_q90, 'zeroshot nrc_V_median / nrc_A_q90')
# ridge on manual: all + per family
F = fe[cols].values.astype(np.float32)
probe_manual(F, ids, 'ridge-manual ALL features')
probe_proxy(F, ids, 'ridge ALL features')
for f, cs in sorted(fam.items()):
    X = fe[cs].values.astype(np.float32)
    probe_manual(X, ids, f'ridge-manual family {f}')
    probe_proxy(X, ids, f'ridge family {f}')
for combo in ['BD', 'BDE', 'ABD', 'ABDEI', 'ABDFGH']:
    cs = sum([fam[c] for c in combo], [])
    X = fe[cs].values.astype(np.float32)
    probe_manual(X, ids, f'ridge-manual families {combo}')
    probe_proxy(X, ids, f'ridge families {combo}')
# source one-hot only
S = pd.get_dummies(meta.source).values.astype(np.float32)
probe_manual(S, meta.id.values, 'ridge-manual source one-hot only')
probe_proxy(S, meta.id.values, 'ridge source one-hot only')
