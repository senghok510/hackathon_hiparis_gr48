"""Describe clusters using original text and features, without sentiment labels."""
from pathlib import Path
import json,time,re,html
import numpy as np,pandas as pd,joblib
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer,ENGLISH_STOP_WORDS
from threadpoolctl import threadpool_limits

P=Path(__file__).resolve().parent;OLD=P.parent/'selfsupervised_20261128';SEED=20261128
FR_STOP='a afin ai ainsi alors après au aucun aucune aussi autre autres aux avait avec avoir avons c ce ceci cela celle celles celui ces cet cette ceux chaque chez comme comment dans de des du dedans dehors depuis deux doit donc dont elle elles en encore entre est et étaient était été être eu eux fait faites fois font hors ici il ils je jusqu juste la le les leur leurs lui là ma mais me mes moins mon même mêmes ne ni nos notre nous on ont ou où par parce pas pendant peu plus plusieurs pour pourquoi quand que quel quelle quelles quels qui quoi sa sans se sera ses si soi soit son sont sous souvent suis sur ta te tel telle telles tels tes toi ton tous tout toute toutes trop très tu un une uns unes vos votre vous y ça cetera lequel laquelle lesquels lesquelles auquel auxquelles auxquels notamment désormais toutefois lorsque puisque'.split()

def keywords(mu,base,names,limit=12):
    score=mu*np.log((mu+1e-4)/(base+1e-4))
    order=np.argsort(score)[::-1]
    out=[]
    for j in order:
        if score[j]<=0:break
        term=names[j]
        # Avoid filling the list with a term and its immediate bigram variants.
        if any(term in t or t in term for t in out):continue
        out.append(term)
        if len(out)==limit:break
    return out

def main():
    u=pd.read_pickle(OLD/'unlabeled.pkl');sources=u.source.to_numpy();texts=u.clean_text.to_numpy()
    counts=np.array([len(re.findall(r'\b\w+\b',str(t))) for t in texts],dtype='int32')
    if (P/'keyword_tfidf.npz').exists():
        t=sparse.load_npz(P/'keyword_tfidf.npz');vec=joblib.load(P/'keyword_vectorizer.joblib')
    else:
        vec=TfidfVectorizer(lowercase=True,strip_accents=None,ngram_range=(1,2),min_df=20,
            max_df=.5,max_features=50000,sublinear_tf=True,dtype=np.float32,
            token_pattern=r'(?u)\b[^\W\d_]{3,}\b',stop_words=sorted(set(ENGLISH_STOP_WORDS)|set(FR_STOP)))
        t=vec.fit_transform(texts)
        sparse.save_npz(P/'keyword_tfidf.npz',t);joblib.dump(vec,P/'keyword_vectorizer.joblib')
    names=vec.get_feature_names_out();source_names=sorted(np.unique(sources))
    global_mean=np.asarray(t.mean(0)).ravel()
    source_mean=np.array([np.asarray(t[sources==s].mean(0)).ravel() for s in source_names])
    featurecols=[c for c in u.select_dtypes('number') if c!='id' and not c.startswith('glove_')]
    f=u[featurecols].to_numpy('float32');med=np.nanmedian(f,axis=0)
    f=np.where(np.isfinite(f),f,med);mu=f.mean(0);sd=f.std(0).clip(1e-5)
    z=np.clip((f-mu)/sd,-8,8)
    source_z=np.array([z[sources==s].mean(0) for s in source_names])
    (P/'profiles').mkdir(exist_ok=True)
    rows=[];lookup={};rng=np.random.default_rng(SEED)
    for fn in sorted((P/'assignments').glob('*.npz')):
        run=fn.stem;view,algo,k=run.split('__');k=int(k)
        if (P/'profiles'/f'{run}.json').exists():
            profiles=json.loads((P/'profiles'/f'{run}.json').read_text())
            for r in profiles:
                flat={key:value for key,value in r.items() if key not in ['features','central','random','boundary']}
                flat.update(keywords=' | '.join(r['keywords']),source_adjusted_keywords=' | '.join(r['source_adjusted_keywords']),sources=json.dumps(r['sources']))
                rows.append(flat)
            lookup[run]=len(profiles)
            continue
        ix=np.load(P/'views'/f'{view}_indices.npy');x=np.load(P/'views'/f'{view}.npy',mmap_mode='r')
        arr=np.load(fn);lab=arr['labels'];conf=arr['confidence'];entropy=arr['entropy']
        # Sparse aggregate across clusters avoids repeatedly scanning the corpus.
        membership=sparse.csr_matrix((np.ones(len(ix),dtype='float32'),(lab,np.arange(len(ix)))),shape=(k,len(ix)))
        ct=np.bincount(lab,minlength=k)
        means=(membership@t[ix]).toarray()/np.maximum(ct[:,None],1)
        model=joblib.load(P/'models'/f'{run}.joblib');profiles=[]
        for c in range(k):
            local=np.flatnonzero(lab==c);ids=ix[local]
            if not len(ids):continue
            sc=np.array([(sources[ids]==s).sum() for s in source_names]);sw=sc/len(ids)
            base=sw@source_mean
            top=keywords(means[c],global_mean,names)
            conditional=keywords(means[c],base,names)
            fmean=z[ids].mean(0);fdiff=fmean-sw@source_z
            fj=np.argsort(np.abs(fdiff))[::-1][:10]
            feat=[dict(feature=featurecols[j],source_adjusted_z=float(fdiff[j]),global_z=float(fmean[j])) for j in fj]
            # Centrality is Euclidean distance for k-means and Mahalanobis distance for GMM.
            center=model.cluster_centers_[c] if algo.startswith('kmeans') else model.means_[c]
            d=np.asarray(x[local])-center
            if algo=='gmm_full':d=d@model.precisions_cholesky_[c]
            elif algo=='gmm_diag':d=d*model.precisions_cholesky_[c]
            dist=(d*d).sum(1)
            central=local[np.argsort(dist)[:min(3,len(local))]]
            random=rng.choice(local,min(3,len(local)),replace=False)
            boundary=local[np.argsort(entropy[local])[-2:][::-1]] if not algo.startswith('kmeans') else []
            def examples(indices):
                return [dict(id=int(u.id.iloc[ix[j]]),source=str(sources[ix[j]]),
                    text=str(texts[ix[j]])[:1600],words=int(counts[ix[j]]),confidence=float(conf[j])) for j in indices]
            r=dict(run=run,view=view,algorithm=algo,k=k,cluster=c,n=len(ids),fraction=len(ids)/len(ix),
                sources={s:int(n) for s,n in zip(source_names,sc) if n},median_words=float(np.median(counts[ids])),
                nrc_V_mean=float(u.nrc_V_mean.iloc[ids].mean()),nrc_A_mean=float(u.nrc_A_mean.iloc[ids].mean()),
                question_fraction=float(u.question_present.iloc[ids].mean()),exclamation_fraction=float(u.exclamation_present.iloc[ids].mean()),
                confidence_mean=float(conf[local].mean()),ambiguous_fraction=float(np.mean(conf[local]<.8)),
                keywords=top,source_adjusted_keywords=conditional,features=feat,
                central=examples(central),random=examples(random),boundary=examples(boundary))
            profiles.append(r)
            flat={key:value for key,value in r.items() if key not in ['features','central','random','boundary']}
            flat.update(keywords=' | '.join(top),source_adjusted_keywords=' | '.join(conditional),sources=json.dumps(r['sources']))
            rows.append(flat)
        (P/'profiles'/f'{run}.json').write_text(json.dumps(profiles,ensure_ascii=False,indent=2))
        lookup[run]=len(profiles)
        print(run,len(profiles),flush=True)
    pd.DataFrame(rows).to_csv(P/'cluster_summary.csv',index=False)
    (P/'profile_manifest.json').write_text(json.dumps(dict(runs=lookup,vocabulary_size=len(names),
        source_adjusted_keywords='cluster mean TFIDF times log ratio to its source-mixture-matched baseline',
        central_examples='nearest fitted center using Euclidean or Mahalanobis distance; not random exemplars'),indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=2):main()
