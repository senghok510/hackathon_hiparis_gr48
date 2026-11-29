"""Label-free cluster sweep. No sentiment targets are opened here.

Uses the previous study's deduplicated, evaluation-excluded training corpus.
Every fit uses a source-balanced subset; validation rows are disjoint from fit.
"""
from pathlib import Path
import json,time,warnings,os
import numpy as np,pandas as pd,joblib
from sklearn.cluster import MiniBatchKMeans,KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import normalize
from sklearn.metrics import (silhouette_score,adjusted_mutual_info_score,
    adjusted_rand_score,davies_bouldin_score)
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

P=Path(__file__).resolve().parent
OLD=P.parent/'selfsupervised_20261128'
SEED=20261128

def make_views():
    u=pd.read_pickle(OLD/'unlabeled.pkl')
    s=pd.read_pickle(OLD/'unlabeled_svd.pkl')
    assert np.array_equal(u.id,s.id)
    n=len(u)
    # Preserve GloVe geometry, rather than standardizing individual coordinates.
    glove=u[[f'glove_mean_{i:02}' for i in range(50)]].to_numpy('float32')
    word=s[[f'tfidf_svd_{i:02}' for i in range(64)]].to_numpy('float32')
    native=np.load(OLD/'representations/native_svd64.npz')['u']
    pca=np.load(OLD/'representations/pca32.npz')['u']
    barlow=np.load(OLD/'representations/native_barlow32.npz')['u']
    bmu=barlow.mean(0);bsd=barlow.std(0).clip(1e-6)
    fr=u.source.isin(['assemblee','senat']).to_numpy()
    views={
        'glove50_cos':(np.arange(n),normalize(np.nan_to_num(glove)),dict(kind='glove',normalize=True)),
        'word64_cos':(np.arange(n),normalize(word),dict(kind='word',normalize=True,cached_translation=True)),
        'all_pca32':(np.arange(n),pca,dict(kind='pca',normalize=False)),
        'native_barlow32_z':(np.arange(n),(barlow-bmu)/bsd,dict(kind='barlow',mean=bmu.tolist(),sd=bsd.tolist())),
        'native_fr32_cos':(np.flatnonzero(fr),normalize(native[fr,:32]),dict(kind='native',language='fr',normalize=True)),
        'native_en32_cos':(np.flatnonzero(~fr),normalize(native[~fr,32:]),dict(kind='native',language='en',normalize=True)),
    }
    # Topic discovery control: remove short interventions, then optionally subtract
    # each source's content-speech mean before normalization. No target labels.
    content=u.clean_text.str.count(r'\b\w+\b').to_numpy()>=40
    ci=np.flatnonzero(content);cw=word[ci].copy();src=u.source.to_numpy()[ci]
    centered=cw.copy();sm={}
    for name in np.unique(src):
        m=src==name;centered[m]-=cw[m].mean(0);sm[str(name)]=cw[m].mean(0).tolist()
    views['content_word64_cos']=(ci,normalize(cw),dict(kind='word',minimum_words=40,normalize=True,cached_translation=True))
    views['content_word64_source_resid_cos']=(ci,normalize(centered),dict(kind='word',minimum_words=40,normalize=True,source_means=sm,cached_translation=True))
    for name,(ix,x,meta) in views.items():
        np.save(P/'views'/f'{name}.npy',x.astype('float32'))
        np.save(P/'views'/f'{name}_indices.npy',ix)
        (P/'views'/f'{name}.json').write_text(json.dumps(meta,indent=2))
    # IDs, source and length are diagnostics only, never input cluster features.
    u[['id','source','group','log_n_words']].to_csv(P/'corpus_index.csv',index=False)
    return u

def balanced_split(source,nfit=30000,nval=8000):
    rng=np.random.default_rng(SEED);fit=[];val=[]
    classes=np.unique(source)
    nv=min(nval//len(classes),min(np.sum(source==s) for s in classes)//4)
    nf=min(nfit//len(classes),min(np.sum(source==s) for s in classes)-nv)
    for src in classes:
        ix=rng.permutation(np.flatnonzero(source==src))
        fit.extend(ix[:nf]);val.extend(ix[nf:nf+nv])
    return rng.permutation(fit),rng.permutation(val)

def assign(model,x):
    y=np.empty(len(x),dtype='int16');conf=np.ones(len(x),dtype='float32')
    ent=np.zeros(len(x),dtype='float32')
    for lo in range(0,len(x),4096):
        b=x[lo:lo+4096]
        if isinstance(model,GaussianMixture):
            pr=model.predict_proba(b)
            y[lo:lo+len(b)]=pr.argmax(1);conf[lo:lo+len(b)]=pr.max(1)
            ent[lo:lo+len(b)]=-(pr*np.log(pr.clip(1e-30))).sum(1)
        else:y[lo:lo+len(b)]=model.predict(b)
    return y,conf,ent

def main():
    for d in ['views','models','assignments']: (P/d).mkdir(exist_ok=True)
    u=make_views();sources=u.source.to_numpy();length=u.log_n_words.to_numpy()
    rows=[]
    if (P/'metrics.csv').exists():rows=pd.read_csv(P/'metrics.csv').to_dict('records')
    done={r['run'] for r in rows}
    for file in sorted((P/'views').glob('*.npy')):
        if file.stem.endswith('_indices'):continue
        view=file.stem;x=np.load(file,mmap_mode='r');ix=np.load(P/'views'/f'{view}_indices.npy')
        src=sources[ix];fit,val=balanced_split(src)
        np.savez(P/'views'/f'{view}_split.npz',fit=fit,val=val)
        jobs=[('kmeans',k) for k in [4,8,16,32,64,128]]
        jobs += [('gmm_diag',k) for k in [4,8,16,32,64]]
        if view in ['glove50_cos','word64_cos','all_pca32']:
            jobs += [('gmm_full',k) for k in [8,16]]
        if view in ['word64_cos','native_fr32_cos','native_en32_cos']:
            jobs += [('kmeans_full',k) for k in [16,32,64]]
        if view in ['glove50_cos','all_pca32']:
            jobs += [('kmeans_full',32)]
        if view.startswith('content_'):
            jobs=[('kmeans_full',k) for k in [4,8,16,32,64,128]]
            jobs += [('gmm_diag',k) for k in [4,8,16,32,64]]
        if view.startswith('topic_'):
            jobs=[('kmeans_full',k) for k in [8,16,32,64]]
            jobs += [('gmm_diag',k) for k in [8,16,32,64]]
        for algo,k in jobs:
            run=f'{view}__{algo}__{k}'
            if run in done:continue
            t=time.time()
            if algo=='kmeans':
                model=MiniBatchKMeans(k,random_state=SEED,n_init=5,batch_size=2048,
                    max_iter=150,max_no_improvement=25,reassignment_ratio=.001)
            elif algo=='kmeans_full':
                model=KMeans(k,random_state=SEED,n_init=5,max_iter=150,algorithm='lloyd')
            else:
                model=GaussianMixture(k,covariance_type=algo[4:],random_state=SEED,
                    n_init=1,max_iter=100,tol=1e-3,reg_covar=1e-4,init_params='k-means++')
            with warnings.catch_warnings(record=True) as ws:
                warnings.simplefilter('always',ConvergenceWarning)
                model.fit(x[fit])
            y,conf,ent=assign(model,x)
            np.savez_compressed(P/'assignments'/f'{run}.npz',labels=y,confidence=conf,entropy=ent)
            joblib.dump(model,P/'models'/f'{run}.joblib')
            counts=np.bincount(y,minlength=k);vy=y[val]
            silix=np.random.default_rng(SEED).choice(val,min(1500,len(val)),replace=False)
            sil=silhouette_score(x[silix],y[silix]) if len(np.unique(y[silix]))>1 else np.nan
            purity=sum(pd.crosstab(y,src).max(axis=1))/len(y)
            lb=pd.qcut(length[ix],10,labels=False,duplicates='drop')
            r=dict(run=run,view=view,algorithm=algo,k=k,n=len(x),fit_n=len(fit),val_n=len(val),
                silhouette=sil,source_ami=adjusted_mutual_info_score(src,y),source_purity=purity,
                length_ami=adjusted_mutual_info_score(lb,y),size_min=int(counts.min()),
                size_max=int(counts.max()),effective_k=float(np.exp(-sum(p*np.log(p) for p in counts/counts.sum() if p>0))),
                confidence_mean=float(conf.mean()),ambiguous_fraction=float(np.mean(conf<.8)),
                entropy_mean=float(ent.mean()),converged=bool(getattr(model,'converged_',True)),
                n_iter=int(getattr(model,'n_iter_',0)),warnings=';'.join(str(w.message) for w in ws),
                db_score=float(davies_bouldin_score(x[val],vy)) if len(np.unique(vy))>1 else np.nan)
            if algo.startswith('gmm'):
                r.update(bic_fit=float(model.bic(x[fit])),aic_fit=float(model.aic(x[fit])),
                    loglik_val=float(model.score(x[val])))
            else:
                r.update(inertia_per_fit=float(model.inertia_/len(fit)))
            # Refit at k=16 with another seed. ARI uses identical held-out rows.
            if k==16 and algo!='gmm_full':
                from sklearn.base import clone
                m2=clone(model).set_params(random_state=SEED+1)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',ConvergenceWarning);m2.fit(x[fit])
                r['seed_ari_val']=float(adjusted_rand_score(vy,m2.predict(x[val])))
                r['replicate_converged']=bool(getattr(m2,'converged_',True))
            r['seconds']=time.time()-t;rows.append(r)
            pd.DataFrame(rows).to_csv(P/'metrics.csv',index=False)
            print(json.dumps(r),flush=True)
    (P/'manifest.json').write_text(json.dumps(dict(seed=SEED,corpus_n=len(u),
        source_counts=u.source.value_counts().to_dict(),fit_per_view=30000,validation_per_view=8000,
        label_free=True,source_balanced_fit=True,unique_text_weighting=True,
        previous_corpus=str(OLD/'unlabeled.pkl'),runs=len(rows)),indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=2):main()
