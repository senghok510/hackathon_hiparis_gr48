"""Prompt sensitivity, grouped bootstrap, and held-out parliament checks."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from evaluate import stats,probe,SEED
P=Path(__file__).resolve().parent

def wccc(p,y,w):
    pm,ym=np.average(p,weights=w),np.average(y,weights=w)
    return 2*np.average((p-pm)*(y-ym),weights=w)/(np.average((p-pm)**2,weights=w)+np.average((y-ym)**2,weights=w)+(pm-ym)**2)

def main():
    l=pd.read_pickle(P/'labels.pkl');y=l[['V_proxy','A_proxy']].values
    pred=np.load(P/'probe_predictions_400.npz');r=[]
    alt=np.load(P/'alternate_prompt_labels.npz')
    ad=pd.DataFrame(alt['y'],index=alt['ids'],columns=['V','A'])
    # Only the independent 5k partition is used for the alternative prompt.
    ii=np.flatnonzero(l.part.eq('holdout5k')&l.id.isin(ad.index))
    ya=ad.loc[l.id.iloc[ii]].values
    for k in pred.files:
        name,draw=k.rsplit('__',1)
        for j,axis in enumerate(['V','A']):
            r.append(dict(method=name,draw=int(draw),axis=axis,n_eval=len(ii),main_ccc=stats(pred[k][ii,j],y[ii,j])['ccc'],**stats(pred[k][ii,j],ya[:,j])))
    pd.DataFrame(r).to_csv(P/'alternate_prompt_results.csv',index=False)
    methods=['raw214','all342','kmeans_distance32','native_kmeans32','group_dae32','family_transformer32','native_raw_dae32','native_token_cnn32','native_token_transformer32','raw214_plus_native_svd64','barlow32','raw214_plus_barlow32','all342_plus_barlow32','native_barlow32','raw214_plus_native_barlow32']
    methods+=['all342_plus_native_aux','native278_plus_native_aux','all342_plus_native_aux_barlow32','native278_plus_native_aux_barlow32']
    methods=[n for n in methods if n+'__0' in pred]
    # Paired text-cluster resampling on one fixed 400-label draw. It reflects
    # evaluation-sample uncertainty, not winner selection or label-draw variation.
    boot=[];mask=l.part.eq('mock_test').values
    groups=pd.factorize(l.loc[mask,'group'])[0];ng=groups.max()+1;rng=np.random.default_rng(SEED)
    weights=[np.bincount(rng.integers(0,ng,ng),minlength=ng)[groups] for _ in range(500)]
    comparisons=[(n,'all342') for n in methods]
    for n,ref in [('all342_plus_native_aux_barlow32','all342_plus_native_aux'),
                  ('native278_plus_native_aux_barlow32','native278_plus_native_aux')]:
        if n in methods and ref in methods:comparisons.append((n,ref))
    for n,ref in comparisons:
        for j,axis in enumerate(['V','A']):
            a=pred[n+'__0'][mask,j];b=pred[ref+'__0'][mask,j];yy=y[mask,j]
            delta=[wccc(a,yy,w)-wccc(b,yy,w) for w in weights]
            boot.append(dict(method=n,reference=ref,draw=0,axis=axis,
                             delta_ccc=float(stats(a,yy)['ccc']-stats(b,yy)['ccc']),
                             lower=float(np.quantile(delta,.025)),upper=float(np.quantile(delta,.975))))
    pd.DataFrame(boot).to_csv(P/'paired_cluster_bootstrap.csv',index=False)
    # 400 distinct labels from the other three sources; no target-source labels.
    rr=[]
    for n in methods:
        if n in ['raw214_plus_barlow32','all342_plus_barlow32']:
            stem=n.removesuffix('_plus_barlow32')
            a=np.load(P/'representations'/f'{stem}.npz');b=np.load(P/'representations/barlow32.npz')
            u=np.column_stack([a['u'],b['u']]);x=np.column_stack([a['e'],b['e']])
        else:
            z=np.load(P/'representations'/f'{n}.npz');u=z['u'];x=z['e']
        x=np.clip((x-u.mean(0))/np.maximum(u.std(0),1e-4),-10,10)
        for source in sorted(l.source.unique()):
            pool=l[(l.part=='pool10k')&(l.source!=source)].drop_duplicates('group')
            m=(l.part=='mock_test')&(l.source==source)
            for draw in range(3):
                rng=np.random.default_rng(SEED+draw);ids=[]
                for k,(_,g) in enumerate(pool.groupby('source')):
                    ids.extend(rng.choice(g.index,134 if k==0 else 133,replace=False))
                _,p,_,_=probe(x,y,np.array(ids),SEED+draw)
                for j,axis in enumerate(['V','A']):
                    rr.append(dict(method=n,heldout_source=source,draw=draw,axis=axis,n_eval=int(m.sum()),**stats(p[m,j],y[m,j])))
        print('transfer',n,flush=True)
    pd.DataFrame(rr).to_csv(P/'source_transfer_results.csv',index=False)
    (P/'robustness_manifest.json').write_text(json.dumps(dict(alternate_prompt_n=len(ii),bootstrap_draw=0,bootstrap_replicates=500,transfer_draws=3,transfer_label_budget=400),indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=2):main()
