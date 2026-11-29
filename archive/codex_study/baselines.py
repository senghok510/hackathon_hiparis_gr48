"""Direct controls, linear self-supervision, PCA, CCA and clustering."""
import json,time
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler
from scipy.linalg import eigh,svd
from sklearn.ensemble import ExtraTreesRegressor
from lightgbm import LGBMRegressor
from common import *

x,cols,meta,ix,y,folds=load();raw=np.load(P/'raw_features.npy',mmap_mode='r')
def inds(f):return [i for i,c in enumerate(cols) if f(c)]
groups={'nrc':inds(lambda c:c.startswith('nrc_')),'glove':inds(lambda c:c.startswith('glove_')),
 'tfidf':inds(lambda c:'tfidf_svd' in c),'lexical_context':inds(lambda c:c.startswith(('nrc_','ctx_'))),
 'all':list(range(x.shape[1])),'all_without_nrc_context':inds(lambda c:not c.startswith(('nrc_','ctx_')))}
for name,idx in groups.items(): probe('direct_'+name,x[:,idx],ix,y,folds,learning_curve=name in ('all','lexical_context','glove','tfidf'))
# Metadata-only control. No IDs or dates are predictive inputs in other models.
source=pd.get_dummies(meta.source).to_numpy(dtype=np.float32)
probe('source_only',source,ix,y,folds)
for algo in ('extra_trees','lightgbm'):
    def make():
        if algo=='extra_trees':return ExtraTreesRegressor(n_estimators=400,min_samples_leaf=5,max_features=.8,n_jobs=8,random_state=SEED)
        return LGBMRegressor(n_estimators=250,num_leaves=7,max_depth=3,min_child_samples=25,learning_rate=.035,reg_lambda=10,verbosity=-1,n_jobs=8,random_state=SEED)
    pred=np.zeros((len(ix['test']),2));oof=np.zeros_like(y);models=[]
    for j in range(2):
        for tr,va in folds:oof[va,j]=make().fit(raw[ix['manual'][tr]],y[tr,j]).predict(raw[ix['manual'][va]])
        m=make().fit(raw[ix['manual']],y[:,j]);models.append(m);pred[:,j]=m.predict(raw[ix['test']])
    joblib.dump(models,OUT/f'{algo}.joblib');record('direct_'+algo,pred,oof,dict(type='supervised_control'))
# Direct, label-free NRC proxies.
for name,c in [('nrc_mean','mean'),('nrc_median','median'),('nrc_tail','q90')]:
    p=np.column_stack([raw[ix['test'],cols.index('nrc_V_'+('q10' if name=='nrc_tail' else c))],raw[ix['test'],cols.index('nrc_A_'+c)]])
    o=np.column_stack([raw[ix['manual'],cols.index('nrc_V_'+('q10' if name=='nrc_tail' else c))],raw[ix['manual'],cols.index('nrc_A_'+c)]])
    record('zero_shot_'+name,p,o,dict(type='no_manual_labels'))
# Semantic view -> complete NRC distribution, with no NRC/context in the inputs.
g=groups['glove'];sem=inds(lambda c:c.startswith(('glove_','tfidf_svd_')))
b=groups['nrc'];proxy_cols=[b.index(cols.index('nrc_V_mean')),b.index(cols.index('nrc_A_mean'))]
for name,idx in [('glove',g),('glove_word',sem)]:
    m=Ridge(alpha=100).fit(x[:,idx],x[:,b]);z=m.predict(x[:,idx]).astype(np.float32)
    joblib.dump(dict(model=m,input_indices=idx,target_indices=b),OUT/f'linear_{name}_nrc.joblib')
    save_rep('linear_'+name+'_nrc',z);probe('ssl_linear_'+name+'_nrc',z,ix,y,folds,learning_curve=True)
    record('zero_shot_linear_'+name+'_nrc',z[ix['test']][:,proxy_cols],z[ix['manual']][:,proxy_cols],dict(type='NRC_pretext_no_manual_labels'))
# Unsupervised PCA controls, fitted across pooled train/test features.
rng=np.random.default_rng(SEED);sample=rng.choice(len(x),min(250000,len(x)),replace=False)
for name,idx in [('all',groups['all']),('semantics',groups['glove']+groups['tfidf'])]:
    m=PCA(n_components=64,svd_solver='randomized',random_state=SEED).fit(x[sample][:,idx]);z=m.transform(x[:,idx]).astype(np.float32)
    joblib.dump(dict(model=m,input_indices=idx),OUT/f'pca_{name}.joblib')
    for k in (16,32,64):save_rep(f'pca_{name}_{k}',z[:,:k]);probe(f'pca_{name}_{k}',z[:,:k],ix,y,folds,learning_curve=k==32)
# Regularized CCA: common directions between semantics and NRC+context.
a=np.asarray(x[:,groups['glove']+groups['tfidf']],dtype=np.float64);bidx=groups['lexical_context'];bmat=np.asarray(x[:,bidx],dtype=np.float64)
ac=a.mean(0);bc=bmat.mean(0);a-=ac;bmat-=bc
aa=a.T@a/len(a)+.1*np.eye(a.shape[1]);bb=bmat.T@bmat/len(a)+.1*np.eye(bmat.shape[1]);ab=a.T@bmat/len(a)
def invsqrt(m):
    w,v=eigh(m);return (v/np.sqrt(np.maximum(w,1e-8)))@v.T
ia=invsqrt(aa);ib=invsqrt(bb);u,s,v=svd(ia@ab@ib,full_matrices=False);w=ia@u[:,:32]
z=(a@w).astype(np.float32);np.savez(OUT/'cca.npz',a_mean=ac,b_mean=bc,weights=w,canonical_correlations=s)
save_rep('cca_semantics_nrc',z);probe('cca_semantics_nrc',z,ix,y,folds,learning_curve=True)
del a,bmat
# Soft topic distances as compact unsupervised features.
idx=groups['glove']+groups['tfidf'];km=MiniBatchKMeans(n_clusters=32,batch_size=4096,n_init=3,random_state=SEED).fit(x[sample][:,idx])
z=np.concatenate([km.transform(x[i:i+20000,idx]).astype(np.float32) for i in range(0,len(x),20000)])
joblib.dump(dict(model=km,input_indices=idx),OUT/'kmeans.joblib');save_rep('kmeans_distances32',z);probe('kmeans_distances32',z,ix,y,folds)
print('BASELINES COMPLETE',flush=True)
