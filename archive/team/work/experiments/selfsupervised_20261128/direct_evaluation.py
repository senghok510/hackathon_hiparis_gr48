"""Evaluate fixed direct weak readouts. No proxy fitting or test-scale matching."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from scipy.special import ndtri
from scipy.stats import spearmanr
from evaluate import ccc,stats
P=Path(__file__).resolve().parent

def normal(ref,x):
    ref=np.sort(ref)
    q=(np.searchsorted(ref,x,side='left')+np.searchsorted(ref,x,side='right'))/(2*len(ref))
    return ndtri(np.clip(q,.0001,.9999))

def main():
    e=pd.read_pickle(P/'eval_features.pkl');l=pd.read_pickle(P/'labels.pkl')
    sc=joblib.load(P/'models'/'scaler.joblib');cols=sc['columns'];_,mu,sd=sc['scaler']
    baseline=np.load(P/'existing_baseline.npz')
    assert np.array_equal(l.id,baseline['ids'])
    preds={'provided_nrc_raw':e[['nrc_V_mean','nrc_A_mean']].values,
           'existing_v2_fixed_hedge':baseline['predictions']}
    u=pd.read_pickle(P/'unlabeled.pkl')
    z=np.column_stack([normal(u[c].values,e[c].values) for c in ['nrc_V_mean','nrc_A_mean']])
    preds['provided_nrc_fixed_hedge']=np.clip([.49,.46]+[.12,.15]*z,0,1)
    reps=P/'representations'
    # Train-free readout: NRC V/A means from feature-prediction heads.
    for stem in ['glove_to_nrc_ridge','glove_to_nrc_mlp','wordsvd_to_nrc_ridge','semantic_to_nrc_ridge','semantic_to_nrc_mlp']:
        f=reps/(stem+'_targets.npz')
        if not f.exists():continue
        a=np.load(f);bcols=[c for c in cols if c.startswith('nrc_')]
        ix=[bcols.index('nrc_V_mean'),bcols.index('nrc_A_mean')]
        idx=[cols.index('nrc_V_mean'),cols.index('nrc_A_mean')]
        pred=a['e'][:,ix]*sd[idx]+mu[idx]
        preds[stem+'_raw_mean']=np.clip(pred,0,1)
        z=np.column_stack([normal(a['u'][:,i],a['e'][:,i]) for i in ix])
        preds[stem+'_fixed_hedge']=np.clip(np.array([.49,.46])+np.array([.12,.15])*z,0,1)
    punc=reps/'semantic_to_punctuation_mlp_targets.npz'
    if punc.exists():
        a=np.load(punc);v=reps/'semantic_to_nrc_mlp_targets.npz';b=np.load(v)
        vi=[c for c in cols if c.startswith('nrc_')].index('nrc_V_mean')
        z=np.column_stack([normal(b['u'][:,vi],b['e'][:,vi]),normal(a['u'][:,0],a['e'][:,0])])
        preds['semantic_nrcV_punctuationA_fixed_hedge']=np.clip([.49,.46]+[.12,.15]*z,0,1)
    # The native token pretext models used a 30k-row scaling reference, so use
    # their own saved target scaler when reading the predicted NRC coordinates.
    tok=joblib.load(P/'models/native_token_vocab.joblib')
    tc=tok['target_columns'];_,tm,ts=tok['scaler']
    vi,ai,pi=[tc.index(c) for c in ['nrc_V_mean','nrc_A_mean','exclamation_present']]
    for kind in ['deepsets','cnn','transformer']:
        f=reps/f'native_token_{kind}_targets.npz'
        if not f.exists():continue
        a=np.load(f);ix=[vi,ai]
        preds[f'native_token_{kind}_raw_mean']=np.clip(a['e'][:,ix]*ts[ix]+tm[ix],0,1)
        z=np.column_stack([normal(a['u'][:,i],a['e'][:,i]) for i in ix])
        preds[f'native_token_{kind}_fixed_hedge']=np.clip([.49,.46]+[.12,.15]*z,0,1)
        z[:,1]=normal(a['u'][:,pi],a['e'][:,pi])
        preds[f'native_token_{kind}_punctuationA_fixed_hedge']=np.clip([.49,.46]+[.12,.15]*z,0,1)
    # Small-label calibrator baseline using existing frozen scores only.
    np.savez_compressed(reps/'existing_v2_scores2.npz',u=baseline['scores'][:10000],e=baseline['scores'])
    rows=[]
    for name,p in preds.items():
        for part in ['pool10k','holdout5k','mock_test']:
            m=l.part.eq(part).values
            for j,axis in enumerate(['V','A']):
                rows.append(dict(method=name,part=part,axis=axis,n_eval=int(m.sum()),**stats(p[m,j],l.loc[m,axis+'_proxy'].values)))
    pd.DataFrame(rows).to_csv(P/'direct_results.csv',index=False)
    np.savez_compressed(P/'direct_predictions.npz',**preds)
    print(pd.DataFrame(rows).query("part=='mock_test'").pivot(index='method',columns='axis',values=['ccc','pearson']).round(3).to_string())

if __name__=='__main__':main()
