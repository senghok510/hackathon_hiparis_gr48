"""Training and label-free feature utilities. No proxy target values are read."""
import json, time, os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
import joblib

P=Path(__file__).resolve().parent
OUT=P/'models';OUT.mkdir(exist_ok=True)
REP=P/'representations';REP.mkdir(exist_ok=True)
PRED=P/'predictions';PRED.mkdir(exist_ok=True)
SEED=2026

def load():
    x=np.load(P/'features.npy',mmap_mode='r');cols=json.loads((P/'columns.json').read_text())
    meta=pd.read_parquet(P/'meta.parquet');ix=np.load(P/'indices.npz')
    y=pd.read_csv(P/'manual_V_A_annotation.csv')[['valence','arousal']].to_numpy()
    mi=ix['manual'];folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=SEED).split(mi,meta.iloc[mi].source,meta.iloc[mi].text_group))
    return x,cols,meta,ix,y,folds

def pearson(a,b):
    a=a-a.mean(0);b=b-b.mean(0)
    return (a*b).sum(0)/np.maximum(np.sqrt((a*a).sum(0)*(b*b).sum(0)),1e-12)

def record(name,pred,oof,info):
    save_array(PRED/f'{name}.npy',pred.astype(np.float32));save_array(PRED/f'{name}_oof.npy',oof.astype(np.float32))
    info.update(name=name,manual_oof_r=pearson(oof,load_y()).tolist())
    with (P/'training_results.jsonl').open('a') as f:f.write(json.dumps(info)+'\n')
    print(name,json.dumps(info),flush=True)

def load_y():return pd.read_csv(P/'manual_V_A_annotation.csv')[['valence','arousal']].to_numpy()

def save_array(path,a):
    path=Path(path);tmp=path.with_name('.'+path.name+'.tmp')
    try:
        with tmp.open('wb') as f:np.save(f,a)
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)

def probe(name,z,ix,y,folds,alphas=(1,10,100,1000),learning_curve=False):
    """Choose regularization independently for V/A using grouped manual OOF only."""
    if os.environ.get('SKIP_EXISTING')=='1' and (PRED/f'{name}.npy').exists() and (PRED/f'{name}_oof.npy').exists():
        try:
            cached=np.load(PRED/f'{name}.npy');oo=np.load(PRED/f'{name}_oof.npy')
            assert cached.shape==(len(ix['test']),2) and oo.shape==y.shape
            print('reusing completed',name,flush=True)
            return cached,oo
        except (ValueError,OSError,AssertionError):pass
    z=np.asarray(z,dtype=np.float32)
    if not np.isfinite(z).all():z=np.nan_to_num(z)
    sc=StandardScaler().fit(z)
    mi=ix['manual'];ti=ix['test'];a_m=np.clip(sc.transform(z[mi]),-10,10)
    def predict_test(model):
        return np.concatenate([model.predict(np.clip(sc.transform(z[ii]),-10,10)) for ii in np.array_split(ti,20)])
    candidates=[]
    for alpha in alphas:
        oof=np.zeros_like(y)
        for tr,va in folds:oof[va]=Ridge(alpha=alpha).fit(a_m[tr],y[tr]).predict(a_m[va])
        candidates.append(oof)
    scores=np.stack([pearson(o,y) for o in candidates]);chosen=scores.argmax(0)
    pred=np.zeros((len(ti),2));oof=np.column_stack([candidates[chosen[j]][:,j] for j in range(2)])
    models=[]
    for j in range(2):
        m=Ridge(alpha=alphas[chosen[j]]).fit(a_m,y[:,j]);pred[:,j]=predict_test(m);models.append(m)
    joblib.dump(dict(scaler=sc,models=models),OUT/f'{name}_probe.joblib')
    record(name,pred,oof,dict(type='ridge_probe',dimensions=z.shape[1],alphas=[alphas[k] for k in chosen],alpha_grid=list(alphas)))
    main_pred=pred
    if learning_curve:
        # Fixed alpha=100 for every budget: no low-budget use of held-out manual labels.
        for n in (200,400):
            for seed in (2026,2027,2028):
                rng=np.random.default_rng(seed);sub=rng.choice(len(mi),n,replace=False)
                m=Ridge(alpha=100).fit(a_m[sub],y[sub]);pred=predict_test(m)
                save_array(PRED/f'{name}_n{n}_s{seed}.npy',pred.astype(np.float32))
                with (P/'learning_curves.jsonl').open('a') as f:f.write(json.dumps(dict(name=f'{name}_n{n}_s{seed}',base=name,n=n,seed=seed,alpha=100))+'\n')
        m=Ridge(alpha=100).fit(a_m,y);pred=predict_test(m)
        save_array(PRED/f'{name}_n622_s2026.npy',pred.astype(np.float32))
        with (P/'learning_curves.jsonl').open('a') as f:f.write(json.dumps(dict(name=f'{name}_n622_s2026',base=name,n=622,seed=2026,alpha=100))+'\n')
    return main_pred,oof

def save_rep(name,z):
    np.save(REP/f'{name}.npy',np.asarray(z,dtype=np.float32));return z
