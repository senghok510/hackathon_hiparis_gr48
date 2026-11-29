"""Small-label RESEARCH ONLY probes. proxy is never read by pretraining scripts.

200/400 labels come exclusively from unique speech groups in pool10k. All CCC
calibration uses those same labels through OOF predictions, never test moments.
"""
from pathlib import Path
import json, time, argparse, zipfile
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

P=Path(__file__).resolve().parent
SEED=20261128

def ccc(p,y):
    den=p.var()+y.var()+(p.mean()-y.mean())**2
    return float(2*np.mean((p-p.mean())*(y-y.mean()))/den) if den else 0.

def stats(p,y):
    return dict(ccc=ccc(p,y),pearson=float(np.corrcoef(p,y)[0,1]) if p.std()>1e-9 else 0.,
                spearman=float(spearmanr(p,y).statistic) if p.std()>1e-9 else 0.,
                rmse=float(np.sqrt(np.mean((p-y)**2))),pred_mean=float(p.mean()),pred_sd=float(p.std()))

def select_labels(l,n,seed):
    rng=np.random.default_rng(seed)
    pool=l[l.part=='pool10k'].drop_duplicates('group')
    return np.concatenate([rng.choice(g.index,n//4,replace=False) for _,g in pool.groupby('source')])

def probe(x,y,ids,seed):
    # No label-target hyperparameter choice uses either holdout set.
    model=RidgeCV(alphas=np.logspace(-1,4,9),alpha_per_target=True).fit(x[ids],y[ids])
    raw=model.predict(x);oof=np.zeros((len(ids),2))
    for tr,va in KFold(5,shuffle=True,random_state=seed).split(ids):
        for j in range(2):
            m=Ridge(alpha=float(model.alpha_[j])).fit(x[ids[tr]],y[ids[tr],j])
            oof[va,j]=m.predict(x[ids[va]])
    # Cross-fitted estimate of prediction spread avoids in-sample expansion bias.
    slope=y[ids].std(0)/np.maximum(oof.std(0),.015)
    calibrated=y[ids].mean(0)+(raw-oof.mean(0))*slope
    return np.clip(raw,0,1),np.clip(calibrated,0,1),model.alpha_,slope

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seeds',type=int,default=5);ap.add_argument('--resume',action='store_true');a=ap.parse_args()
    l=pd.read_pickle(P/'labels.pkl');y=l[['V_proxy','A_proxy']].values.astype('float64')
    rows=[];saved={};meta=[];t=time.time();completed=set()
    if a.resume and (P/'probe_predictions_400.npz').exists():
        old=np.load(P/'probe_predictions_400.npz');saved={k:old[k] for k in old.files}
        rows=pd.read_csv(P/'probe_results.csv').to_dict('records')
        meta=json.loads((P/'probe_fits.json').read_text())
        completed={k.rsplit('__',1)[0] for k in saved if k.endswith('__'+str(a.seeds-1))}
    # A training process may still be finishing a different representation.
    # Read only complete archives; a subsequent --resume includes new ones.
    reps={f.stem:f for f in sorted((P/'representations').glob('*.npz')) if zipfile.is_zipfile(f)}
    # Latents plus original features answer whether compression adds information.
    for name,f in list(reps.items()):
        if name in ['dae32','group_dae32','family_transformer32','native_token_cnn32','native_token_transformer32','native_masked_token_transformer32','barlow32','semantic_to_nrc_mlp_latent32']:
            reps['raw214_plus_'+name]=(P/'representations'/'raw214.npz',f)
        if name=='barlow32':reps['all342_plus_barlow32']=(P/'representations'/'all342.npz',f)
    for name,f in reps.items():
        if name in completed:continue
        if isinstance(f,tuple):
            z=[np.load(ff) for ff in f];u=np.column_stack([a['u'][:min(len(aa['u']) for aa in z)] for a in z]);x=np.column_stack([a['e'] for a in z])
        else:
            z=np.load(f);u=z['u'];x=z['e']
        assert len(x)==len(l),name
        mu=u.mean(0);sd=np.maximum(u.std(0),1e-4);x=np.clip((x-mu)/sd,-10,10).astype('float64')
        for n in [200,400]:
            for draw in range(a.seeds):
                seed=SEED+draw;ids=select_labels(l,n,seed)
                assert len(set(l.loc[ids,'group']))==len(ids)
                raw,cal,alpha,slope=probe(x,y,ids,seed)
                if n==400: saved[f'{name}__{draw}']=cal.astype('float32')
                for part in ['holdout5k','mock_test']:
                    mask=l.part.eq(part).values
                    for j,axis in enumerate(['V','A']):
                        for calibration,pred in [('raw',raw),('oof_moments',cal)]:
                            rows.append(dict(method=name,n_labels=n,draw=draw,part=part,axis=axis,
                                             calibration=calibration,n_eval=int(mask.sum()),**stats(pred[mask,j],y[mask,j])))
                        if n==400:
                            for source in sorted(l.source.unique()):
                                m=mask & l.source.eq(source).values
                                rows.append(dict(method=name,n_labels=n,draw=draw,part=part+'__'+source,axis=axis,
                                                 calibration='oof_moments',n_eval=int(m.sum()),**stats(cal[m,j],y[m,j])))
                meta.append(dict(method=name,n_labels=n,draw=draw,alpha=alpha.tolist(),calibration_slope=slope.tolist()))
        pd.DataFrame(rows).to_csv(P/'probe_results.csv',index=False)
        print(name,'done',len(rows),'seconds',round(time.time()-t),flush=True)
    np.savez_compressed(P/'probe_predictions_400.npz',**saved)
    (P/'probe_fits.json').write_text(json.dumps(meta,indent=2))
    r=pd.DataFrame(rows)
    summary=r.groupby(['method','n_labels','part','axis','calibration']).agg(
        ccc_mean=('ccc','mean'),ccc_sd=('ccc','std'),pearson_mean=('pearson','mean'),
        spearman_mean=('spearman','mean'),rmse_mean=('rmse','mean')).reset_index()
    summary.to_csv(P/'probe_summary.csv',index=False)
    print(summary[(summary.n_labels==400)&(summary.part=='mock_test')&(summary.calibration=='oof_moments')]
          .pivot(index='method',columns='axis',values='ccc_mean').round(3).to_string())

if __name__=='__main__':
    with threadpool_limits(limits=3): main()
