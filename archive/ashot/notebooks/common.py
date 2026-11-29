"""Socle partagé : aucun accès aux cibles avant gel des prédictions."""
from pathlib import Path
import hashlib, json, re, warnings, os
import numpy as np
import pandas as pd
from scipy import stats as st
from scipy.special import ndtri
from sklearn.preprocessing import QuantileTransformer
from sklearn.linear_model import Ridge
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from threadpoolctl import threadpool_limits
from schema import FAMILIES, BASE_COLS, META, ANCHORS
SEED=42
TARGETS=dict(V='valence_chunks_weighted_mean',A='arousal_chunks_weighted_mean')
MOMENTS={'V':(.485,.081),'A':(.518,.079)}
MODES=['brut','zscore','quantile_uniforme','quantile_normal','midrank_uniforme','midrank_normal','presence_intensite']
PROC=re.compile(r"^(?:la parole est à|la séance est (?:ouverte|levée|suspendue)|l.amendement n[°o]|je mets aux voix|le scrutin est|the (?:question is|house will|clerk will)|i call (?:on |the )|the floor is|the (?:honourable|honorable|hon\.) member has the floor|order[,!. ]|the amendment is)",re.I)
def norm_text(s): return re.sub(r'\s+',' ',str(s).casefold()).strip()
def root_path():
    p=Path.cwd(); return p.parent if p.name=='notebooks' else p

def prepare(root, sample_n=60000, chunk=10000, threads=2):
    """Facultatif : reconstruire le cache UNE SEULE FOIS, avant les 5 notebooks."""
    root=Path(root); cache=root/'processed/benchmark_cache'; cache.mkdir(parents=True,exist_ok=True)
    if any((cache/f).exists() for f in ['train_sample.parquet','test_proxy.parquet','masks.npz']):
        raise FileExistsError('Cache existant ou incomplet : ne pas écraser. Déplacer le cache si reconstruction voulue.')
    data=root/'data'; yp=data/'y_test_1pct_mock_rescaled.csv'; ids=pd.read_csv(yp,usecols=['id'],dtype={'id':'string'}).id
    assert ids.is_unique and ids.notna().all(); ids=set(ids)
    def read(p):
        header=pd.read_csv(p,nrows=0).columns
        assert not set(TARGETS.values())&set(header)
        return pd.read_csv(p,usecols=META+BASE_COLS,dtype={'id':'string','clean_text':'string'},chunksize=chunk,low_memory=False)
    parts=[]
    for ch in read(data/'x_test_final.csv'):
        q=ch[ch.id.isin(ids)]
        if len(q): parts.append(q)
    te=pd.concat(parts,ignore_index=True).copy(); assert te.id.is_unique and set(te.id)==ids
    te['text_group']=te.clean_text.fillna('').map(norm_text); lookup=set(te.text_group)
    seen=set(); parts=[]; rng=np.random.default_rng(SEED); total=0
    for ch in read(data/'x_train_final.csv'):
        total+=len(ch); assert not set(ch.id)&ids
        seen.update(set(ch.clean_text.fillna('').map(norm_text))&lookup)
        q=ch[rng.random(len(ch))<min(1,sample_n/869896)]
        if len(q): parts.append(q)
    tr=pd.concat(parts,ignore_index=True).copy(); assert tr.id.is_unique
    tr['text_group']=tr.clean_text.fillna('').map(norm_text); te['seen_in_train']=te.text_group.isin(seen)
    fit=pd.util.hash_pandas_object(tr.text_group,index=False).to_numpy(dtype=np.uint64)%5!=0; ref=~fit
    assert fit.sum()>100 and ref.sum()>20
    for k,kwargs in [('E',dict(analyzer='word',ngram_range=(1,2),max_features=30000)),('I',dict(analyzer='char',ngram_range=(3,5),max_features=50000))]:
        print('Construction',k,flush=True)
        vec=TfidfVectorizer(**kwargs,min_df=2,dtype=np.float32,sublinear_tf=True)
        with threadpool_limits(limits=threads):
            mat=vec.fit_transform(tr.loc[fit,'clean_text'].fillna('')); svd=TruncatedSVD(n_components=64,n_iter=5,random_state=SEED).fit(mat)
            def project(d):
                m=np.vstack([svd.transform(vec.transform(d.clean_text.iloc[i:i+chunk].fillna(''))) for i in range(0,len(d),chunk)])
                return pd.concat([d,pd.DataFrame(m,columns=FAMILIES[k],index=d.index)],axis=1)
            tr=project(tr); te=project(te)
        del mat,vec,svd
    tr.to_parquet(cache/'train_sample.parquet');te.to_parquet(cache/'test_proxy.parquet');np.savez_compressed(cache/'masks.npz',fit=fit,ref=ref)
    (cache/'manifest.json').write_text(json.dumps(dict(seed=SEED,train_rows=total,sample_rows=len(tr),ei_mode='native TFIDF SVD 64',fit_rows=int(fit.sum()),ref_rows=int(ref.sum())),indent=2))
    print('Cache prêt',cache)

def zpair(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float); mu=a.mean(axis=0); sd=a.std(axis=0); sd=np.where(sd>1e-10,sd,1.)
    return (a-mu)/sd,(b-mu)/sd

def midrank(a,b,normal=False):
    vals,counts=np.unique(a,return_counts=True); u=(np.cumsum(counts)-counts/2)/len(a)
    def f(x):
        q=np.interp(x,vals,u); return ndtri(q) if normal else q
    return f(a),f(b)

def transform(a,b,mode='midrank_normal',vector=False,scale=True):
    a=np.asarray(a,float);b=np.asarray(b,float); a=np.where(np.isfinite(a),a,np.nan);b=np.where(np.isfinite(b),b,np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning); med=np.nanmedian(a,axis=0)
    med=np.nan_to_num(med,nan=0.);a=np.where(np.isnan(a),med,a);b=np.where(np.isnan(b),med,b)
    if mode=='brut': pass
    elif mode=='zscore': a,b=zpair(a,b)
    elif mode in ('quantile_uniforme','quantile_normal'):
        q=QuantileTransformer(n_quantiles=min(1000,len(a)),output_distribution='normal' if mode.endswith('normal') else 'uniform',subsample=len(a),random_state=SEED);a=q.fit_transform(a);b=q.transform(b)
    elif mode.startswith('midrank'):
        v=[midrank(x,y,mode.endswith('normal')) for x,y in zip(a.T,b.T)];a=np.column_stack([x for x,y in v]);b=np.column_stack([y for x,y in v])
    elif mode=='presence_intensite':
        aa=[];bb=[]
        for x,y in zip(a.T,b.T):
            px=x>0;py=y>0
            if not vector and x.min()>=0 and (x==0).mean()>=.2 and np.unique(x).size>2:
                u=np.zeros(len(x));v=np.zeros(len(y));u[px],v[py]=midrank(x[px],y[py],True);aa.extend([px,u]);bb.extend([py,v])
            else: aa.append(x);bb.append(y)
        a=np.column_stack(aa);b=np.column_stack(bb)
    else: raise ValueError(mode)
    # Pour Ridge : variance unitaire APRÈS transformation, même pénalité par colonne.
    if scale: a,b=zpair(a,b)
    return a.astype('float32'),b.astype('float32')

def mean_pairs(pairs):
    pairs=list(pairs); assert pairs
    return np.mean([a for a,b in pairs],axis=0),np.mean([b for a,b in pairs],axis=0)

def standardized(pair): return zpair(*pair)

def ridge(a,b,y,alpha=10.):
    m=Ridge(alpha=alpha).fit(a,y); return m.predict(a),m.predict(b)

def calibrate(p,mu,sd):
    p=np.asarray(p,float); s=p.std()
    if s<1e-10: raise ValueError('Signal constant')
    return mu+sd*(p-p.mean())/s

def score(y,p):
    y=np.asarray(y,float);p=np.asarray(p,float);sy=y.std() if np.ptp(y)>0 else 0.;sp=p.std() if np.ptp(p)>0 else 0.;cov=np.mean((y-y.mean())*(p-p.mean()));den=sy**2+sp**2+(y.mean()-p.mean())**2
    return dict(n=len(y),ccc=2*cov/den if den else np.nan,pearson=cov/(sy*sp) if sy*sp else np.nan,spearman=st.spearmanr(y,p).statistic if sy*sp else np.nan,mae=np.mean(abs(y-p)),mean=p.mean(),sd=sp)

class Bench:
    def __init__(self,root,name,threads=2,boot=200,allow_legacy=True):
        self.root=Path(root);self.out=self.root/'results'/name;self.out.mkdir(parents=True,exist_ok=True);self.threads=threads;self.boot=boot
        self.y_path=self.root/'data/y_test_1pct_mock_rescaled.csv';cache=self.root/'processed/benchmark_cache'
        paths=[cache/f for f in ['train_sample.parquet','test_proxy.parquet','masks.npz']]
        if not all(p.is_file() for p in paths): raise FileNotFoundError('Cache absent : exécuter python common.py --prepare UNE FOIS (voir README).')
        if not (cache/'manifest.json').exists():
            if not allow_legacy: raise ValueError('Cache sans manifeste')
            print('Cache 02 historique sans manifeste : provenance E/I à vérifier (ne pas mélanger les bases).')
        self.tr=pd.read_parquet(paths[0]);self.te=pd.read_parquet(paths[1]);m=np.load(paths[2]);self.fit=m['fit'].astype(bool);self.ref=m['ref'].astype(bool)
        self.tr.id=self.tr.id.astype('string');self.te.id=self.te.id.astype('string')
        assert len(self.fit)==len(self.ref)==len(self.tr) and np.array_equal(self.ref,~self.fit) and self.fit.sum()>20 and self.ref.sum()>10
        assert self.tr.id.is_unique and self.te.id.is_unique and not set(self.tr.id)&set(self.te.id)
        for d in (self.tr,self.te):
            assert set(sum(FAMILIES.values(),[])+META)<=set(d.columns) and not set(TARGETS.values())&set(d.columns)
            assert 'text_group' in d
        assert not set(self.tr.loc[self.fit,'text_group'])&set(self.tr.loc[self.ref,'text_group'])
        ids=pd.read_csv(self.y_path,usecols=['id'],dtype={'id':'string'}).id;assert ids.is_unique and set(ids)==set(self.te.id)
        self.nr=int(self.ref.sum());self.nt=len(self.te);self.pred={};self.reg=[];self._anchors=None;self._views={};self.settings={}
        self.fit_text=self.tr.loc[self.fit,'clean_text'].fillna('').astype(str).tolist();self.other_text=pd.concat([self.tr.loc[self.ref,'clean_text'],self.te.clean_text]).fillna('').astype(str).tolist()
        self.baseline_path=self.root/'submissions/two_feature_rescaled_v0.54_v0.60.csv'
        print('Fit / ref / eval:',self.fit.sum(),self.nr,self.nt)
    def pair(self,cols): return self.tr.loc[self.fit,cols].to_numpy(float),pd.concat([self.tr.loc[self.ref,cols],self.te[cols]],ignore_index=True).to_numpy(float)
    def view(self,k,mode='midrank_uniforme'):
        key=(k,mode)
        if key not in self._views:self._views[key]=transform(*self.pair(FAMILIES[k]),mode,vector=k in 'DEI')
        return self._views[key]
    def clear_views(self): self._views.clear()
    def composite(self,terms,mode='midrank_normal'):
        parts=[]
        for c,sign in terms:
            a,b=transform(*self.pair([c]),mode);parts.append((sign*a.mean(axis=1),sign*b.mean(axis=1)))
        return standardized(mean_pairs(parts))
    def anchors(self):
        if self._anchors is None:
            self._anchors={t:{k:self.composite(terms) for k,terms in groups.items()} for t,groups in ANCHORS.items()}
            a,b=self.pair(['nrc_hit_count_log'])
            for t in 'VA':
                x,y=self._anchors[t]['B'];x[a[:,0]==0]=0;y[b[:,0]==0]=0
        return self._anchors
    def teacher(self,t,keys=None):
        d=self.anchors()[t];return standardized(mean_pairs(d[k] for k in (list(d) if keys is None else keys) if k in d))
    def procedure(self):
        y=np.array([bool(PROC.search(norm_text(s))) for s in self.fit_text],float)
        if y.sum()<5 or (1-y).sum()<5: raise ValueError('Trop peu d’ancres procédure')
        pp=[standardized(ridge(*self.view(k,'zscore'),y)) for k in 'DEI'];return standardized(mean_pairs(pp))
    def experts(self,t,mode='midrank_uniforme',teacher_keys=None,student_keys='ABDEFGHI'):
        d=self.anchors()[t];keys=list(d) if teacher_keys is None else list(teacher_keys); result={}
        for k in student_keys:
            use=[j for j in keys if j!=k and j in d]
            if not use: continue
            a,b=self.view(k,mode); y,_=self.teacher(t,use);result[k]=standardized(ridge(a,b,y))
        return result
    def add(self,name,t,pair,description=''):
        # pair = fit + (ref, eval) ; ou uniquement vecteur eval pour baseline / archive
        if isinstance(pair,tuple): p=np.asarray(pair[1],float)[self.nr:]
        else:p=np.asarray(pair,float)
        if p.shape!=(self.nt,) or not np.isfinite(p).all():raise ValueError(f'Prédiction invalide {name}/{t}: {p.shape}')
        if p.std()<1e-10:print('Constant ignoré',name,t);return
        if (name,t) in self.pred:raise ValueError('Doublon modèle')
        self.pred[name,t]=p;self.reg.append(dict(model=name,target=t,description=description))
    def historical(self,path=None):
        path=Path(path or self.baseline_path)
        if not path.exists(): print('Baseline absente',path);return None
        d=pd.read_csv(path,dtype={'id':'string'}).set_index('id');assert d.index.is_unique and set(self.te.id)<=set(d.index)
        assert np.isfinite(d[list(TARGETS.values())].to_numpy()).all()
        return d
    def add_baseline(self):
        d=self.historical()
        if d is not None:
            for t,c in TARGETS.items():self.add('TwoFeature_historique',t,d.loc[self.te.id,c].to_numpy(),'Prédictions soumises historiques ; pas réentraînées')
    def finish(self):
        # Moments fixés auparavant, rescaling sur X évalué : diagnostic transductif LOCAL.
        # Les scores bruts sont conservés ; clipping séparé et moments effectifs enregistrés.
        out=self.out;cols={'id':self.te.id.to_numpy()}; distributions=[];pdict={}
        for (n,t),p in self.pred.items():
            cal=calibrate(p,*MOMENTS[t]);clip=np.clip(cal,0,1)
            for v,arr in [('raw',p),('cal_local',cal),('clip_final',clip)]:
                cols[f'{n}|{t}|{v}']=arr;pdict[n,t,v]=arr
            distributions.append(dict(model=n,target=t,mean_raw=p.mean(),sd_raw=p.std(),mean_cal=cal.mean(),sd_cal=cal.std(),mean_clip=clip.mean(),sd_clip=clip.std(),n_clip=int(np.sum(cal!=clip))))
        if not self.pred: raise ValueError('Aucun modèle')
        frozen=out/'predictions_frozen.csv';pd.DataFrame(cols).to_csv(frozen,index=False)
        pd.DataFrame(self.reg).to_csv(out/'model_registry.csv',index=False);pd.DataFrame(distributions).to_csv(out/'prediction_distributions.csv',index=False)
        (out/'config.json').write_text(json.dumps(dict(seed=SEED,moments_local=MOMENTS,fit=int(self.fit.sum()),ref=self.nr,eval=self.nt,threads=self.threads,bootstrap=self.boot,sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),settings=self.settings,cache_ids_sha256=hashlib.sha256(('\n'.join(self.tr.id)+'\n'+''.join(self.fit.astype(int).astype(str))).encode()).hexdigest(),calibration='local X eval only; no Y values; not submission'),indent=2))
        # Première lecture des valeurs de Y.
        labels=pd.read_csv(self.y_path,dtype={'id':'string'}).set_index('id').loc[self.te.id];ys={t:labels[c].to_numpy(float) for t,c in TARGETS.items()};assert all(np.isfinite(y).all() for y in ys.values())
        rows=[]; subs=[]; mask0=np.ones(self.nt,bool); overlap=~self.te.seen_in_train.to_numpy(bool) if 'seen_in_train' in self.te else mask0
        for (n,t,v),p in pdict.items():
            for scope,mask in [('all',mask0),('no_exact_overlap',overlap)]:rows.append(dict(model=n,target=t,variant=v,scope=scope,**score(ys[t][mask],p[mask])))
            if v=='cal_local':
                for group,values in [('source',self.te.source),('length',pd.cut(np.expm1(self.te.log_n_words.astype(float)),[-np.inf,10,50,200,np.inf])),('coverage',pd.cut(self.te.nrc_word_coverage.astype(float),[-np.inf,0,.4,.7,np.inf]))]:
                    for val in values.dropna().unique():
                        mask=(values==val).to_numpy();
                        if mask.sum()>=20:subs.append(dict(model=n,target=t,group=group,level=str(val),**score(ys[t][mask],p[mask])))
        res=pd.DataFrame(rows);res.to_csv(out/'metrics.csv',index=False);pd.DataFrame(subs).to_csv(out/'subgroups.csv',index=False)
        # Bootstrap apparié : tous les modèles, pas seulement les gagnants ; pas de correction multiplicité.
        groups=list(self.te.groupby('text_group',sort=False).indices.values());rng=np.random.default_rng(SEED)
        for t in 'VA':
            keys=[k for k in pdict if k[1]==t and k[2]=='cal_local'];
            if not keys or not self.boot:continue
            mat=np.stack([pdict[k] for k in keys]);y=ys[t]; draws=[]
            for _ in range(self.boot):
                ix=np.concatenate([groups[j] for j in rng.integers(len(groups),size=len(groups))]);x=mat[:,ix];yy=y[ix];m=x.mean(1);s=x.var(1);cov=np.mean((x-m[:,None])*(yy-yy.mean()),axis=1);draws.append(2*cov/(s+yy.var()+(m-yy.mean())**2))
            draws=np.asarray(draws);base=next((i for i,k in enumerate(keys) if k[0]=='TwoFeature_historique'),None); rr=[]
            for i,k in enumerate(keys):
                lo,hi=np.quantile(draws[:,i],[.025,.975]);dl,dh=np.quantile(draws[:,i]-draws[:,base],[.025,.975]) if base is not None else (np.nan,np.nan);rr.append(dict(model=k[0],target=t,ccc_low=lo,ccc_high=hi,delta_low=dl,delta_high=dh))
            pd.DataFrame(rr).to_csv(out/f'bootstrap_{t}.csv',index=False)
        main=res.query("scope=='all' and variant=='cal_local'")
        import matplotlib.pyplot as plt
        for t in 'VA':
            top=main[main.target==t].sort_values('ccc',ascending=False).head(15)
            if len(top):
                ax=top.sort_values('ccc').plot.barh(x='model',y='ccc',legend=False,figsize=(9,max(4,len(top)*.35)),title=f'CCC local — {t} (exploratoire)');ax.figure.tight_layout();ax.figure.savefig(out/f'top_{t}.png',dpi=130);plt.show();plt.close(ax.figure)
        return main.sort_values(['target','ccc'],ascending=[True,False])

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--root',type=Path,default=root_path());p.add_argument('--sample-n',type=int,default=60000);a=p.parse_args()
    if a.prepare:prepare(a.root,a.sample_n)
