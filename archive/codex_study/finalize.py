"""Freeze results, write candidate submissions, plot, and independently audit."""
import importlib.metadata as md
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import P,PRED
from evaluate import rescale,ccc,MEAN,SD

meta=pd.read_parquet(P/'meta.parquet');ix=np.load(P/'indices.npz');test=meta.iloc[ix['test']]
r=pd.read_csv(P/'results.csv');core=r[~r.name.str.contains('_n200_|_n400_|_n622_')].copy()
out=P/'submissions';out.mkdir(exist_ok=True)
# These candidates cover a strong control, a training-selected blend, and SSL.
candidates=['direct_extra_trees','ensemble_direct_trees','ensemble_manual_oof_simplex','augment_all_ssl_semantics_to_nrc_context']
candidates=list(dict.fromkeys(candidates+[core.iloc[0]['name']]))
checks=[]
for name in candidates:
    pred=rescale(np.load(PRED/f'{name}.npy'))
    d=pd.DataFrame({'id':test.id.to_numpy(),'valence_chunks_weighted_mean':pred[:,0],'arousal_chunks_weighted_mean':pred[:,1]})
    d.to_csv(out/f'{name}.csv',index=False,float_format='%.10f')
    read=pd.read_csv(out/f'{name}.csv');values=read.iloc[:,1:].to_numpy()
    assert len(read)==372812 and read.id.is_unique and np.array_equal(read.id,test.id)
    assert np.isfinite(values).all() and values.min()>=0 and values.max()<=1
    assert np.max(np.abs(values.mean(0)-MEAN))<1e-8 and np.max(np.abs(values.std(0)-SD))<1e-8
    checks.append(dict(name=name,rows=len(d),mean=values.mean(0).tolist(),sd=values.std(0).tolist(),min=values.min(0).tolist(),max=values.max(0).tolist()))
# Independent cross-check: CCC equals correlation times a moments-only factor.
target=pd.read_csv(P/'y_test_1pct_mock_rescaled.csv');ei=ix['evaluation'];loc=pd.Series(np.arange(len(test)),index=ix['test']).loc[ei].to_numpy();y=target.iloc[:,1:].to_numpy()
max_error=0
for name in core.name:
    p=rescale(np.load(PRED/f'{name}.npy')[loc]);score=ccc(p,y)
    rr=np.array([np.corrcoef(p[:,j],y[:,j])[0,1] for j in range(2)])
    factor=2*p.std(0)*y.std(0)/(p.var(0)+y.var(0)+(p.mean(0)-y.mean(0))**2)
    max_error=max(max_error,float(np.max(np.abs(score-rr*factor))))
assert max_error<1e-10
cal=pd.read_csv(P/'calibration_checks.csv')
assert np.max(np.abs(cal[['mean_V','mean_A']].to_numpy()-MEAN))<1e-7
assert np.max(np.abs(cal[['sd_V','sd_A']].to_numpy()-SD))<1e-7
packages={m:md.version(m) for m in ['numpy','pandas','scipy','scikit-learn','torch','pyarrow','lightgbm','matplotlib','joblib']}
(P/'environment_versions.json').write_text(json.dumps(packages,indent=2))
(P/'verification.json').write_text(json.dumps(dict(submissions=checks,ccc_independent_max_error=max_error,scored_models=len(r),core_configurations=len(core),label_budget_fits=len(r)-len(core)),indent=2))
# Compact latents for every annotated or evaluation row enable independent audits.
select=np.unique(np.r_[ix['manual'],ix['evaluation']]);compact=P/'compact_latents';compact.mkdir(exist_ok=True)
for name in ['dae32','scarf32','ssl_semantics_to_nrc_context','ssl_semantics_to_all_derived','token_dae32','token_nrc32']:
    z=np.load(P/'representations'/f'{name}.npy',mmap_mode='r')[select]
    d=pd.DataFrame(z,columns=[f'latent_{j:02d}' for j in range(z.shape[1])]);d.insert(0,'id',meta.iloc[select].id.to_numpy());d.to_parquet(compact/f'{name}.parquet',index=False)
# Fixed-alpha learning-curve aggregates, separate from tuned full-data models.
lc=pd.DataFrame([json.loads(s) for s in (P/'learning_curves.jsonl').read_text().splitlines()]).drop_duplicates('name',keep='last')
l=lc.merge(r[['name','ccc_V','ccc_A','ccc_mean']],on='name',validate='one_to_one')
summary=l.groupby(['base','n']).agg(fits=('name','count'),ccc_V=('ccc_V','mean'),ccc_A=('ccc_A','mean'),ccc_mean=('ccc_mean','mean'),subset_sd=('ccc_mean','std')).reset_index()
summary.to_csv(P/'learning_curve_summary.csv',index=False)
from plot_results import make_plots
make_plots(P)
print(json.dumps(dict(core_models=len(core),all_fits=len(r),submissions=checks,ccc_error=max_error),indent=2),flush=True)
