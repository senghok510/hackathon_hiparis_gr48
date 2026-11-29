"""Inference for the direct controls using supplied features and saved weights.

python predict_from_features.py /path/x_test_final.csv --model ensemble_direct_trees --output candidate.csv
"""
import argparse,json,os
from pathlib import Path
import joblib,numpy as np,pandas as pd
from common import P
from evaluate import rescale

ap=argparse.ArgumentParser();ap.add_argument('features',type=Path);ap.add_argument('--model',choices=['direct_extra_trees','direct_lightgbm','direct_all','ensemble_direct_trees'],default='ensemble_direct_trees');ap.add_argument('--output',type=Path,required=True);ap.add_argument('--svd-dir',type=Path)
args=ap.parse_args();cols=json.loads((P/'columns.json').read_text())
if args.features.suffix=='.csv':d=pd.read_csv(args.features,usecols=lambda c:c=='id' or c in cols)
else:d=pd.read_parquet(args.features)
svd=args.svd_dir or args.features.parent/'tfidf_svd'
for family,path in [('tfidf_svd_','svd_word.parquet'),('char_tfidf_svd_','svd_char.parquet')]:
    if any(c not in d for c in cols if c.startswith(family)):
        z=pd.read_parquet(svd/path).set_index('id').reindex(d.id)
        for c in z:d[c]=z[c].to_numpy()
raw=d[cols].to_numpy(dtype=np.float32,copy=True);pre=joblib.load(P/'preprocessing.joblib')
for j in range(raw.shape[1]):raw[~np.isfinite(raw[:,j]),j]=pre['median'][j]
predictions={}
for name in (['direct_all','direct_extra_trees','direct_lightgbm'] if args.model=='ensemble_direct_trees' else [args.model]):
    if name=='direct_all':
        z=np.clip(pre['scaler'].transform(raw),-8,8);head=joblib.load(P/'models'/'direct_all_probe.joblib');z=np.clip(head['scaler'].transform(z),-10,10)
        pred=np.column_stack([m.predict(z) for m in head['models']])
    else:
        algo=name.removeprefix('direct_');models=joblib.load(P/'models'/f'{algo}.joblib');pred=np.column_stack([m.predict(raw) for m in models])
    predictions[name]=pred
if args.model=='ensemble_direct_trees':
    pred=np.mean([(a-a.mean(0))/np.maximum(a.std(0),1e-8) for a in predictions.values()],axis=0)
else:pred=predictions[args.model]
pred=rescale(pred);out=pd.DataFrame({'id':d.id,'valence_chunks_weighted_mean':pred[:,0],'arousal_chunks_weighted_mean':pred[:,1]})
args.output.parent.mkdir(parents=True,exist_ok=True);out.to_csv(args.output,index=False,float_format='%.10f')
print(json.dumps(dict(model=args.model,rows=len(out),mean=pred.mean(0).tolist(),sd=pred.std(0).tolist(),output=str(args.output)),indent=2))
