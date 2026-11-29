"""Add the team's existing label-free native lexicon/rule features as controls.

This data-preparation script needs pyarrow but not torch. It reads no targets.
"""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent;ROOT=P.parents[2]
sys.path.insert(0,str(ROOT/'work'))
from lexfeat import rule_features

def main():
    u=pd.read_parquet(P/'unlabeled.parquet');e=pd.read_parquet(P/'eval_features.parquet')
    cache=pd.concat([pd.read_parquet(ROOT/'work/cache/train_feats.parquet'),pd.read_parquet(ROOT/'work/cache/test_feats.parquet')]).drop_duplicates('id').set_index('id')
    cols=[c for c in cache if c.startswith('lx_')];us=[]
    for f in [u,e]:
        z=cache.reindex(f.id)[cols].reset_index(drop=True)
        assert not set(f.id)-set(cache.index)
        r=pd.concat([rule_features(f.iloc[i:i+5000]) for i in range(0,len(f),5000)],ignore_index=True)
        z=pd.concat([z,r],axis=1);us.append(z)
        print('native auxiliary rows',len(f),flush=True)
    columns=list(us[0]);x=us[0].values.astype('float32');y=us[1].values.astype('float32')
    med=np.nanmedian(x,axis=0);med=np.where(np.isfinite(med),med,0)
    x=np.where(np.isfinite(x),x,med);y=np.where(np.isfinite(y),y,med)
    mu=x.mean(0);sd=np.maximum(x.std(0),1e-4);x=np.clip((x-mu)/sd,-8,8);y=np.clip((y-mu)/sd,-8,8)
    out=P/'representations'
    np.savez_compressed(out/'native_auxiliary.npz',u=x,e=y)
    for name,base,barlow in [('all342_plus_native_aux','all342',None),
                             ('native278_plus_native_aux','raw214_plus_native_svd64',None),
                             ('all342_plus_native_aux_barlow32','all342','barlow32'),
                             ('native278_plus_native_aux_barlow32','raw214_plus_native_svd64','native_barlow32')]:
        a=np.load(out/f'{base}.npz');uu=[a['u'],x];ee=[a['e'],y]
        if barlow:
            b=np.load(out/f'{barlow}.npz');uu.append(b['u']);ee.append(b['e'])
        np.savez_compressed(out/f'{name}.npz',u=np.column_stack(uu),e=np.column_stack(ee))
        print(name,flush=True)
    (P/'native_auxiliary_manifest.json').write_text(json.dumps(dict(columns=columns,median=med.tolist(),mean=mu.tolist(),sd=sd.tolist(),n=len(u),rule='existing lexfeat.py formulas; missing values imputed from unlabeled medians; no target fits'),indent=2))

if __name__=='__main__':main()
