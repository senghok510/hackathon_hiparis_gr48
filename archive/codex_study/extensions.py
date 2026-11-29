"""Latent augmentation, nonlinear probes and ensembles; manual targets only."""
import json
import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import minimize
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from common import *
x,cols,meta,ix,y,folds=load()
lex=[i for i,c in enumerate(cols) if c.startswith(('nrc_','ctx_'))]
names=['dae32','ssl_semantics_to_nrc_context','ssl_semantics_to_punctuation_style','scarf32','token_dae32','token_nrc32']
for name in names:
    z=np.load(REP/f'{name}.npy',mmap_mode='r')
    augmented=np.concatenate([x[:,lex],z],axis=1)
    probe('augment_lexical_'+name,augmented,ix,y,folds)
    if name in ('dae32','ssl_semantics_to_nrc_context','token_nrc32'):
        probe('augment_all_'+name,np.concatenate([x,z],axis=1),ix,y,folds,alphas=(10,100,1000,10000))
probe('direct_all_wide_alpha',x,ix,y,folds,alphas=(10,100,1000,10000,100000))
# Nonlinear probes on frozen latents. Kernel width and ridge penalty selected on
# grouped manual folds, without using proxy scores.
for name,z in [('dae32',np.load(REP/'dae32.npy')),('pca_all_32',np.load(REP/'pca_all_32.npy'))]:
    sc=StandardScaler().fit(z);z=sc.transform(z);a=z[ix['manual']];b=z[ix['test']]
    d=cdist(a,a,'sqeuclidean');med=np.median(d[d>0]);candidates=[];configs=[]
    for width in (.25,1,4):
        kernel=np.exp(-d/(med*width))
        for alpha in (.01,.1,1,10):
            oof=np.zeros_like(y)
            for tr,va in folds:oof[va]=KernelRidge(alpha=alpha,kernel='precomputed').fit(kernel[np.ix_(tr,tr)],y[tr]).predict(kernel[np.ix_(va,tr)])
            candidates.append(oof);configs.append((width,alpha))
    scores=np.stack([pearson(v,y) for v in candidates]);chosen=scores.argmax(0)
    pred=np.zeros((len(b),2));oof=np.column_stack([candidates[chosen[j]][:,j] for j in range(2)]);models=[]
    for j in range(2):
        width,alpha=configs[chosen[j]];m=KernelRidge(alpha=alpha,kernel='precomputed').fit(np.exp(-d/(med*width)),y[:,j]);models.append(m)
        for start in range(0,len(b),5000):pred[start:start+5000,j]=m.predict(np.exp(-cdist(b[start:start+5000],a,'sqeuclidean')/(med*width)))
    joblib.dump(dict(scaler=sc,manual_latents=a,median_distance=med,models=models,configs=[configs[k] for k in chosen]),OUT/f'rbf_{name}.joblib')
    record('rbf_'+name,pred,oof,dict(type='nonlinear_frozen_latent_probe',configs=[configs[k] for k in chosen]))

# Equal weights fixed by model family before external evaluation.
ensembles={
 'ensemble_direct_ssl_ae':['direct_all','ssl_semantics_to_nrc_context','dae32'],
 'ensemble_direct_trees':['direct_all','direct_extra_trees','direct_lightgbm'],
 'ensemble_diverse':['direct_all','direct_extra_trees','ssl_semantics_to_nrc_context','dae32','token_nrc32'],
}
def unit(a):return (a-a.mean(0))/np.maximum(a.std(0),1e-8)
for name,parts in ensembles.items():
    pred=np.mean([unit(np.load(PRED/f'{n}.npy')) for n in parts],axis=0)
    oof=np.mean([unit(np.load(PRED/f'{n}_oof.npy')) for n in parts],axis=0)
    record(name,pred,oof,dict(type='fixed_equal_weight_ensemble',members=parts))
# A small regularized simplex blend, fitted ONLY to out-of-fold manual predictions.
parts=['direct_all','direct_extra_trees','direct_lightgbm','ssl_semantics_to_nrc_context','dae32','token_nrc32']
oo=np.stack([unit(np.load(PRED/f'{n}_oof.npy')) for n in parts],axis=1)
pp=np.stack([unit(np.load(PRED/f'{n}.npy')) for n in parts],axis=1)
out=np.zeros((len(pp),2));crossfit=np.zeros_like(y);weights=[]
for j in range(2):
    def fit(a,b):
        n=a.shape[1];u=np.ones(n)/n
        def obj(w):
            q=a@w;return -float(pearson(q[:,None],b[:,None])[0])+.02*np.sum((w-u)**2)
        r=minimize(obj,u,bounds=[(0,1)]*n,constraints={'type':'eq','fun':lambda w:w.sum()-1},method='SLSQP')
        assert r.success,r.message
        return r.x
    for tr,va in folds:crossfit[va,j]=oo[va,:,j]@fit(oo[tr,:,j],y[tr,j])
    w=fit(oo[:,:,j],y[:,j]);weights.append(w.tolist());out[:,j]=pp[:,:,j]@w
record('ensemble_manual_oof_simplex',out,crossfit,dict(type='manual_OOF_simplex_blend',members=parts,weights=weights,meta_crossfit=True))
(OUT/'ensemble_weights.json').write_text(json.dumps(dict(members=parts,weights=weights),indent=2))
print('EXTENSIONS COMPLETE',flush=True)
