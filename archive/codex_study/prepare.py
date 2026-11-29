"""Prepare corpus features. Label values are deliberately not read here."""
import hashlib, json, os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

P=Path(__file__).resolve().parent
local=json.loads((P/'source_manifest.json').read_text())
DATA=Path(os.environ.get('DEMOCRACY_DATA_ROOT',P.parent.parent))
cached=not (DATA/'x_train_final.csv').exists()
if cached:
    remote=json.loads((P/'remote_manifest.json').read_text())
    assert local==remote, 'Cached data does not match supplied data'
parts=[]; texts=[]
for s in ['train','test']:
    if cached:
        d=pd.read_parquet(f'/workspace/hick/ssl/{s}_feats.parquet')
        t=pd.read_parquet(f'/workspace/hick/ssl/{s}_text.parquet')
    else:
        full=pd.read_csv(DATA/f'x_{s}_final.csv')
        t=full[['id','clean_text']].copy();d=full.drop(columns='clean_text')
    assert np.array_equal(d.id,t.id)
    d['split']=s; parts.append(d);texts.append(t)
d=pd.concat(parts,ignore_index=True); t=pd.concat(texts,ignore_index=True)
cols=local['train']['columns'].copy()
paths=[Path('/workspace/hick/tr')/n if cached else DATA/'tfidf_svd'/n for n in ['svd_word.parquet','svd_char.parquet']]
for path in paths:
    s=pd.read_parquet(path).set_index('id').reindex(d.id)
    assert not s.isna().any().any()
    d=pd.concat([d,s.reset_index(drop=True)],axis=1)
    cols+=list(s.columns)
x=d[cols].to_numpy(dtype=np.float32,copy=True)
missing=(~np.isfinite(x)).sum(axis=0)
med=np.nanmedian(np.where(np.isfinite(x),x,np.nan),axis=0)
for j in range(x.shape[1]): x[~np.isfinite(x[:,j]),j]=med[j]
np.save(P/'raw_features.npy',x)
sc=StandardScaler().fit(x); z=np.clip(sc.transform(x),-8,8).astype(np.float32)
np.save(P/'features.npy',z);joblib.dump({'scaler':sc,'median':med,'clip':8},P/'preprocessing.joblib')
norm=t.clean_text.fillna('').str.lower().str.replace(r'\s+',' ',regex=True).str.strip()
meta=d[['id','source','split']].copy();meta['text_group']=pd.util.hash_pandas_object(norm,index=False).to_numpy()
meta['n_char']=t.clean_text.fillna('').str.len();meta.to_parquet(P/'meta.parquet',index=False)
dictionary=json.loads((P/'feature_dictionary.json').read_text());families={r['Exact column']:r['Family'] for r in dictionary}
(P/'columns.json').write_text(json.dumps(cols,indent=2))
(P/'families.json').write_text(json.dumps({c:families[c] for c in cols},indent=2))
manual=pd.read_csv(P/'manual_V_A_annotation.csv',usecols=['id'])
ev=pd.read_csv(P/'y_test_1pct_mock_rescaled.csv',usecols=['id'])
idx=pd.Series(np.arange(len(d)),index=d.id)
mi=idx.loc[manual.id].to_numpy();ei=idx.loc[ev.id].to_numpy()
np.savez(P/'indices.npz',manual=mi,evaluation=ei,test=np.flatnonzero(d.split.eq('test')),train=np.flatnonzero(d.split.eq('train')))
assert len(set(mi)&set(ei))==0 and not idx.index.duplicated().any()
audit={'rows':len(d),'dimensions':len(cols),'missing_by_column':dict(zip(cols,missing.tolist())),
       'source_counts':meta.source.value_counts().to_dict(),'manual_sources':meta.iloc[mi].source.value_counts().to_dict(),
       'evaluation_sources':meta.iloc[ei].source.value_counts().to_dict(),
       'manual_unique_texts':int(meta.iloc[mi].text_group.nunique()),'evaluation_unique_texts':int(meta.iloc[ei].text_group.nunique()),
       'evaluation_text_overlap_manual':int(meta.iloc[ei].text_group.isin(meta.iloc[mi].text_group).sum())}
(P/'audit.json').write_text(json.dumps(audit,indent=2)); print(json.dumps({k:v for k,v in audit.items() if k!='missing_by_column'},indent=2),flush=True)
