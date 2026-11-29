"""ONLY evaluation module: proxy targets are never imported by a training program."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from common import P,PRED

MEAN=np.array([.485,.518]);SD=np.array([.081,.079])
def rescale(p):
    p=np.asarray(p,dtype=np.float64);s=p.std(0)
    if np.any(s<1e-12):
        # A constant predictor cannot attain a nonzero target SD.
        s=np.maximum(s,1e-12)
    z=(p-p.mean(0))/s
    q=np.clip(MEAN+z*SD,0,1)
    # Clipping alone can change moments, especially for sparse lexical proxies.
    # Solve a monotone clipped affine map using only the supplied moments.
    for j in range(2):
        if abs(q[:,j].mean()-MEAN[j])>1e-10 or abs(q[:,j].std()-SD[j])>1e-10:
            def residual(theta):
                v=np.clip(theta[0]+np.exp(theta[1])*z[:,j],0,1)
                return np.array([v.mean()-MEAN[j],v.std()-SD[j]])
            fit=least_squares(residual,[MEAN[j],np.log(SD[j])],xtol=1e-12,ftol=1e-12,gtol=1e-12,max_nfev=500)
            if np.max(np.abs(residual(fit.x)))>1e-7:
                raise ValueError('Cannot match supplied moments within [0,1] for this predictor')
            q[:,j]=np.clip(fit.x[0]+np.exp(fit.x[1])*z[:,j],0,1)
    return q

def ccc(p,t):
    p=np.asarray(p,dtype=np.float64);t=np.asarray(t,dtype=np.float64)
    return 2*np.mean((p-p.mean(0))*(t-t.mean(0)),axis=0)/(p.var(0)+t.var(0)+(p.mean(0)-t.mean(0))**2)

if __name__=='__main__':
    meta=pd.read_parquet(P/'meta.parquet');ix=np.load(P/'indices.npz');ei=ix['evaluation'];ti=ix['test'];mi=ix['manual']
    target=pd.read_csv(P/'y_test_1pct_mock_rescaled.csv')
    assert np.array_equal(target.id,meta.iloc[ei].id)
    y=target.iloc[:,1:].to_numpy(dtype=float)
    loc=pd.Series(np.arange(len(ti)),index=ti).loc[ei].to_numpy()
    strict=~meta.iloc[ei].text_group.isin(meta.iloc[mi].text_group).to_numpy()
    sources=meta.iloc[ei].source.to_numpy();rows=[];subrows=[];momentrows=[]
    for f in sorted(PRED.glob('*.npy')):
        if f.stem.endswith('_oof'):continue
        p=np.load(f);assert p.shape==(len(ti),2),f
        e=rescale(p[loc]);global_p=rescale(p);cg=ccc(global_p[loc],y);c=ccc(e,y)
        cs=ccc(rescale(p[loc][strict]),y[strict])
        row=dict(name=f.stem,n=len(y),ccc_V=c[0],ccc_A=c[1],ccc_mean=c.mean(),strict_n=int(strict.sum()),strict_ccc_V=cs[0],strict_ccc_A=cs[1],strict_ccc_mean=cs.mean(),global_calibration_ccc_mean=cg.mean())
        rows.append(row)
        momentrows.append(dict(name=f.stem,mean_V=e[:,0].mean(),mean_A=e[:,1].mean(),sd_V=e[:,0].std(),sd_A=e[:,1].std(),min=e.min(),max=e.max()))
        for s in np.unique(sources):
            mask=sources==s;sc=ccc(e[mask],y[mask]);subrows.append(dict(name=f.stem,source=s,n=int(mask.sum()),ccc_V=sc[0],ccc_A=sc[1],ccc_mean=sc.mean()))
    d=pd.DataFrame(rows).sort_values('ccc_mean',ascending=False);d.to_csv(P/'results.csv',index=False)
    pd.DataFrame(subrows).to_csv(P/'source_results.csv',index=False);pd.DataFrame(momentrows).to_csv(P/'calibration_checks.csv',index=False)
    # 500 paired cluster bootstrap draws preserve dependence among repeated texts.
    lc_pattern='_n200_|_n400_|_n622_'
    top=d[~d.name.str.contains(lc_pattern)].head(6).name.tolist()
    essentials=['direct_all','direct_extra_trees','dae32','ssl_semantics_to_nrc_context','token_nrc32','augment_all_dae32','augment_all_ssl_semantics_to_nrc_context']
    selected=list(dict.fromkeys(top+[n for n in essentials if n in set(d.name)]))
    main=d[d.name.isin(selected)]
    groups=meta.iloc[ei].text_group.to_numpy();uniq,inv=np.unique(groups,return_inverse=True)
    rng=np.random.default_rng(2026);draws=[np.bincount(rng.integers(len(uniq),size=len(uniq)),minlength=len(uniq))[inv] for _ in range(500)]
    boot={};ci=[]
    for name in main.name:
        p=np.load(PRED/f'{name}.npy')[loc];scores=[]
        for w in draws:
            idx=np.repeat(np.arange(len(y)),w);scores.append(ccc(rescale(p[idx]),y[idx]))
        scores=np.stack(scores);boot[name]=scores
        lo,hi=np.quantile(scores,[.025,.975],axis=0);ml,mh=np.quantile(scores.mean(1),[.025,.975])
        ci.append(dict(name=name,V_low=lo[0],V_high=hi[0],A_low=lo[1],A_high=hi[1],mean_low=ml,mean_high=mh))
    pd.DataFrame(ci).to_csv(P/'bootstrap_ci.csv',index=False)
    if 'direct_all' in boot:
        deltas=[]
        for name,b in boot.items():
            diff=b-boot['direct_all'];lo,hi=np.quantile(diff.mean(1),[.025,.975])
            deltas.append(dict(name=name,reference='direct_all',delta_mean_low=lo,delta_mean_high=hi))
        pd.DataFrame(deltas).to_csv(P/'paired_bootstrap_deltas.csv',index=False)
    print(d[~d.name.str.contains(lc_pattern)].to_string(index=False),flush=True)
    print('EVALUATION COMPLETE',flush=True)
