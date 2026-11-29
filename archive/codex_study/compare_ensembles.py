"""Paired uncertainty for the two leading ensembles; evaluation only."""
import json
import numpy as np
import pandas as pd
from common import P,PRED
from evaluate import ccc,rescale
meta=pd.read_parquet(P/'meta.parquet');ix=np.load(P/'indices.npz');ei=ix['evaluation'];ti=ix['test']
loc=pd.Series(np.arange(len(ti)),index=ti).loc[ei].to_numpy();y=pd.read_csv(P/'y_test_1pct_mock_rescaled.csv').iloc[:,1:].to_numpy()
names=['ensemble_manual_oof_simplex','ensemble_direct_trees'];ps=[np.load(PRED/f'{n}.npy')[loc] for n in names]
uniq,inv=np.unique(meta.iloc[ei].text_group.to_numpy(),return_inverse=True);rng=np.random.default_rng(2026);ds=[]
for _ in range(500):
    counts=np.bincount(rng.integers(len(uniq),size=len(uniq)),minlength=len(uniq))[inv];ii=np.repeat(np.arange(len(ei)),counts)
    ds.append(ccc(rescale(ps[0][ii]),y[ii])-ccc(rescale(ps[1][ii]),y[ii]))
ds=np.array(ds);base=ccc(rescale(ps[0]),y)-ccc(rescale(ps[1]),y);lo,hi=np.quantile(ds.mean(1),[.025,.975])
data=dict(first=names[0],second=names[1],delta_V=base[0],delta_A=base[1],delta_mean=base.mean(),delta_mean_low=lo,delta_mean_high=hi,bootstrap_resamples=500)
(P/'ensemble_comparison.json').write_text(json.dumps(data,indent=2));print(json.dumps(data,indent=2))
