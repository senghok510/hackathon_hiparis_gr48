"""Expériences 03–07. Aucun y proxy dans les fonctions de construction."""
import numpy as np
import pandas as pd
import re
from scipy.optimize import minimize
from scipy.special import betaln, expit, softmax
from sklearn.decomposition import PCA, FactorAnalysis, FastICA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score
from common import *

def combine(p,q,w=.5): return tuple((1-w)*a+w*b for a,b in zip(standardized(p),standardized(q)))
def aggregate(d):return standardized(mean_pairs(d.values()))
def evalvec(B,p):return p[1][B.nr:]
def hist_fusion(B):
    base=B.historical();path=B.root/'results/02_multiview/predictions_frozen.csv'
    if base is None or not path.exists(): print('Fusion 02 archivée ignorée : baseline ou archive absente');return
    d=pd.read_csv(path,dtype={'id':'string'}).set_index('id');assert d.index.is_unique and set(B.te.id)<=set(d.index)
    for t,mode in [('V','midrank_normal'),('A','quantile_uniforme')]:
        c=f'8experts_{mode}|{t}|cal';x=base.loc[B.te.id,TARGETS[t]].to_numpy(float);y=d.loc[B.te.id,c].to_numpy(float)
        B.add('experts_archive02',t,y,'Prédictions gelées du benchmark 02')
        for w in [.2,.5]:B.add(f'ensemble_archive02_{w}',t,(1-w)*x+w*y,'Poids sur scores déjà calibrés, expérience historique exploratoire')

def sent_counts(texts):
    # Segmentation alternative, pas une reproduction officielle : fin [.!?]+ ou fin de texte.
    def one(s):
        ss=re.findall(r'[^.!?]+[.!?]*|[.!?]+',s);ss=[x for x in ss if x.strip()]
        return sum('!' in x for x in ss),len(ss)
    return np.asarray([one(s) for s in texts],float)

def two_feature(B,raw_path=None):
    B.add_baseline();hist_fusion(B)
    if raw_path:
        d=B.historical(raw_path)
        if d is not None:
            for t,c in TARGETS.items():
                raw=d[c].to_numpy(float); mu,sd={'V':(.4774,.1599),'A':(.2976,.2369)}[t]
                old=np.clip(calibrate(raw,mu,sd),0,1)
                for name,x in [('sorties_brutes_historiques',raw),('clipping_initial_simule',old)]: B.add(name,t,pd.Series(x,index=d.index).loc[B.te.id].to_numpy(),'Ancien clipping simulé avec moments approximatifs, pas reproduction exacte')
    else:print('Sorties brutes originales non fournies : ablation clipping historique indisponible.')
    proc=B.procedure();anti=tuple(-x for x in proc)
    for mode in MODES:
        ex=B.composite([('native_exclamation_sentence_fraction',1)],mode)
        val=B.composite([('nrc_V_q10',1),('native_negations_density',-1)],mode)
        B.add('paire_A_'+mode,'A',combine(ex,anti),'Paire directionnelle, procédure apprise DEI ; pas OLS historique')
        B.add('paire_V_'+mode,'V',val,'Paire lexique + négation, poids égaux standardisés')
    a,b=sent_counts(B.fit_text),sent_counts(B.other_text);k,n=a.T;mask=n>0
    def loss(theta):
        al,be=np.exp(theta);return -np.sum(betaln(k[mask]+al,n[mask]-k[mask]+be)-betaln(al,be))
    opt=minimize(loss,np.log([.5,9.5]),method='L-BFGS-B',bounds=[(-8,8)]*2);al,be=np.exp(opt.x)
    print('Beta-binomial:',opt.success,al,be)
    if opt.success:
        post=tuple((x[:,0]+al)/(x[:,1]+al+be) for x in [a,b]);presence=tuple((x[:,0]>0).astype(float) for x in [a,b]);B.add('beta_binomial_procedure','A',combine(post,anti),'Lissage beta-binomial appris sur fit');B.add('beta_presence_procedure','A',combine(combine(post,presence),anti),'Présence et fréquence régularisée')
    B.add('fraction_reconstruite_procedure','A',combine(tuple(x[:,0]/np.maximum(1,x[:,1]) for x in (a,b)),anti),'Contrôle segmentation alternative non lissée')
    # Deux mécanismes synthétiques : toutes les familles, coefficients fixés a priori.
    av=B.anchors();rhet=standardized(mean_pairs(av['A'][k] for k in 'AFGH'));act=combine(rhet,av['A']['B'],.2)
    polar=standardized(mean_pairs(av['V'][k] for k in 'BH'));stance=standardized(mean_pairs(av['V'][k] for k in 'FG'))
    sem=aggregate(B.experts('V','midrank_normal',teacher_keys='BH',student_keys='DEI'))
    surface=B.composite([('native_titlecase_word_fraction',1)])
    # Student alternatif E : apprend le composite B, pas le stu_V historique.
    stu=standardized(ridge(*B.view('E','zscore'),B.teacher('V','B')[0]))
    B.add('student_E_plus_titlecase','V',combine(stu,surface),'Alternative stu_V : Ridge sur E natif, Teacher NRC, poids égaux ; pas reproduction')
    B.add('student_E_seul','V',stu,'Contrôle du Student alternatif')
    # titlecase : sens positif hypothétique, variante sans ce terme également testée.
    B.add('two_latent_A','A',combine(act,anti),'Activation (ABFGH) + anti-procédure (DEI)')
    B.add('two_latent_V','V',combine(combine(polar,sem),combine(stance,surface,.2)),'Polarité BHD/E/I + positionnement F/G/A (style natif F)')
    B.add('two_latent_V_sans_titlecase','V',combine(combine(polar,sem),stance),'Sans hypothèse sur titlecase')
    for name,t,p,q in [('interaction_A','A',act,anti),('interaction_V','V',combine(polar,sem),stance)]:
        p,q=standardized(p),standardized(q);interaction=tuple(x*y for x,y in zip(p,q));B.add(name,t,tuple(.5*x+.5*y+.15*z for x,y,z in zip(p,q,interaction)),'Interaction fixe 0.15 ; hypothèse non ajustée')
    for t in 'VA':B.add('huit_experts_midrank_uniforme',t,aggregate(B.experts(t)),'8 vues, Teacher hors bloc')

def teachers(B,boost=False):
    av=B.anchors();proc=B.procedure();
    for t in 'VA':
        specs={'NRC': 'B','rhetorique':'AFG','contexte':'H','complet':'ABFGH','sans_NRC':'AFGH'}
        for name,keys in specs.items():
            T=B.teacher(t,keys);B.add('teacher_'+name,t,T,'Composite direct '+keys)
            d=B.experts(t,teacher_keys=keys);s=aggregate(d);B.add('students_'+name,t,s,'Ridge hors bloc ; blocs sans cible hors bloc ignorés');B.add('fusion_'+name,t,combine(T,s),'50/50 teacher + student')
            if name in ('complet','sans_NRC'):
                B.add('students_'+name+'_sans_B',t,aggregate({k:v for k,v in d.items() if k!='B'}),'Retrait de B de la fusion, Teacher inchangé')
            if boost:
                a,b=zip(*(B.view(k,'zscore') for k in 'DEI'));a=np.column_stack(a);b=np.column_stack(b);m=HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=15,l2_regularization=5,random_state=SEED).fit(a,T[0]);B.add('boost_'+name,t,(m.predict(a),m.predict(b)),'Boosting sur DEI')
        # Débruitage empirique approximatif : variance conditionnelle s²/h + plancher.
        a,b=B.pair([f'nrc_{t}_mean',f'nrc_{t}_std','nrc_hit_count_log']);x=a[:,0];h=np.expm1(np.clip(a[:,2],0,20));valid=np.isfinite(a).all(1)&(h>0)
        mu=np.mean(x[valid]);noise=np.maximum(a[valid,1]**2/np.maximum(h[valid],1),.0004);tau=max(np.var(x[valid])-noise.mean(),.0004)
        def denoise(d):
            h=np.expm1(np.clip(d[:,2],0,20));v=np.maximum(d[:,1]**2/np.maximum(h,1),.0004);w=tau/(tau+v);return np.where((h>0)&np.isfinite(d).all(1),mu+w*(d[:,0]-mu),mu)
        B.add('NRC_shrinkage',t,(denoise(a),denoise(b)),'Hypothèse log1p hits et variance approx, planchers fixes')
        mats=[B.view(k) for k in 'DEI'];aa=np.column_stack([a for a,b in mats]);bb=np.column_stack([b for a,b in mats]);B.add('student_NRC_shrinkage',t,ridge(aa,bb,denoise(a)),'Ridge DEI sur NRC lissé')
        B.add('teacher_robuste',t,tuple(np.median([p[j] for p in av[t].values()],axis=0) for j in [0,1]),'Médiane des ancres familiales')
        if t=='A':B.add('teacher_anti_procedure',t,combine(B.teacher(t,'AFG'),tuple(-x for x in proc)),'Rhétorique + anti-procédure')
    # Même pénalité, même pseudo-label, échelle des entrées harmonisée.
    B.clear_views()
    for mode in ['zscore','quantile_uniforme','quantile_normal','midrank_uniforme','midrank_normal','presence_intensite']:
        for t in 'VA':B.add('experts_controle_'+mode,t,aggregate(B.experts(t,mode)),'Ridge alpha=10, standardisation finale des colonnes')
        B.clear_views()
    B.add_baseline()

def latent(B,ncomp=8):
    # Estimation non supervisée des espaces ; orientation faible par ancres, pas de Y.
    xs=[B.view(k,'zscore') for k in FAMILIES];a=np.column_stack([x for x,y in xs]);b=np.column_stack([y for x,y in xs]);rng=np.random.default_rng(SEED);sub=rng.choice(len(a),min(len(a),15000),replace=False)
    spaces={}
    def project(name,model,x,y,idx=None):
        model.fit(x if idx is None else x[idx]);spaces[name]=(model.transform(x),model.transform(y))
    project('ACP',PCA(n_components=ncomp,random_state=SEED),a,b)
    sig=[max(np.sqrt(np.linalg.eigvalsh(x.T@x/len(x))[-1]),1e-6) for x,y in xs]
    af=np.column_stack([x/s for (x,y),s in zip(xs,sig)]);bf=np.column_stack([y/s for (x,y),s in zip(xs,sig)])
    project('AFM',PCA(n_components=ncomp,random_state=SEED),af,bf)
    project('FA',FactorAnalysis(n_components=ncomp,max_iter=100,random_state=SEED),af,bf,sub)
    project('ICA',FastICA(n_components=ncomp,whiten='unit-variance',max_iter=350,random_state=SEED),af,bf,sub)
    # MAXVAR GCCA ridge : SVD des blocs blanchis régularisés. Pas de matrice n×n.
    def whiten(x,y,lam=.1):
        s,u=np.linalg.eigh(x.T@x/len(x));w=(u*(1/np.sqrt(np.maximum(s,0)+lam)))@u.T;return x@w,y@w
    w=[whiten(x,y) for x,y in xs];u=np.column_stack([x for x,y in w]);v=np.column_stack([y for x,y in w]);p=PCA(n_components=ncomp,random_state=SEED).fit(u);z=p.transform(u);z2=p.transform(v)
    spaces['GCCA_MAXVAR']=(z,z2)
    # CCA ridge entre blocs lexicaux/contextuels et les six autres vues.
    x=np.column_stack([B.view(k,'zscore')[0] for k in 'BH']);xx=np.column_stack([B.view(k,'zscore')[1] for k in 'BH']);y=np.column_stack([B.view(k,'zscore')[0] for k in 'ADFGEI']);yy=np.column_stack([B.view(k,'zscore')[1] for k in 'ADFGEI']);x,xx=whiten(x,xx);y,yy=whiten(y,yy);u,s,vt=np.linalg.svd(x.T@y/len(x),full_matrices=False);spaces['CCA_ridge']=((x@u[:,:ncomp]+y@vt[:ncomp].T)/2,(xx@u[:,:ncomp]+yy@vt[:ncomp].T)/2)
    diagnostics=[]
    for name,(x,y) in spaces.items():
        x,y=zpair(x,y)
        for t in 'VA':
            T=B.teacher(t)[0];w=x.T@T/len(x);w=w/max(np.linalg.norm(w),1e-10)
            B.add(name+'_orientation_ancres',t,(x@w,y@w),'Espace sans Y, orientation par covariance avec ancres TRAIN')
            for j,vv in enumerate(w):diagnostics.append(dict(space=name,target=t,axis=j,orientation_weight=vv))
        for j in range(x.shape[1]):
            # Associations aux features pour interprétation, sans Y.
            coeff=(af.T@x[:,j])/len(x);ix=np.argsort(abs(coeff))[-8:][::-1]
            for i in ix:diagnostics.append(dict(space=name,axis=j,feature=sum(FAMILIES.values(),[])[i],covariance=coeff[i]))
    pd.DataFrame(diagnostics).to_csv(B.out/'latent_diagnostics.csv',index=False);B.add_baseline()

RULES={
 'procedure':PROC,
 'confrontation':re.compile(r"\b(?:inadmissible|scandaleux|honteux|mensonge|unacceptable|disgraceful|outrageous|shameful|you are wrong|vous avez tort)\b",re.I),
 'gratitude':re.compile(r"\b(?:je (?:tiens à )?remercie|je vous remercie|félicitations|rendre hommage|thank you|i thank|congratulations|pay tribute)\b",re.I),
 'argumentation':re.compile(r"\b(?:parce que|pour cette raison|nous proposons|en conséquence|because|therefore|we propose|for this reason)\b",re.I),
 'question':re.compile(r"^(?:quel(?:le|s|les)?|pourquoi|comment|combien|what|why|how|when|could (?:you|the))\b.*\?",re.I),
 'interjection':re.compile(r"^(?:bravo|exactement|absolument|non|oui|hear,? hear|indeed|rubbish|nonsense|no|yes)[ !.?]*$",re.I)}
def regimes(B):
    names=list(RULES);deflabels=lambda s:[i for i,k in enumerate(names) if RULES[k].search(norm_text(s))]
    def labels(texts):
        q=[deflabels(s) for s in texts];return np.array([x[0] if len(x)==1 else -1 for x in q])
    y=labels(B.fit_text);other=labels(B.other_text);counts=pd.Series(y[y>=0]).value_counts();active=counts[counts>=10].index.to_numpy();mask=np.isin(y,active)
    if len(active)<2:raise ValueError('Ancres de régimes insuffisantes : augmenter SAMPLE_N')
    print('Ancres exclusives fit:',{names[int(k)]:int(counts[k]) for k in active})
    pairs=[B.view(k,'zscore') for k in 'DEI'];a=np.column_stack([x for x,z in pairs]);b=np.column_stack([z for x,z in pairs]);model=LogisticRegression(C=.5,max_iter=250,class_weight='balanced',random_state=SEED).fit(a[mask],y[mask]);p,q=model.predict_proba(a),model.predict_proba(b)
    known=np.isin(other[:B.nr],model.classes_)
    if known.any():print('Balanced accuracy sur ancres de ref (pas vérité des régimes):',balanced_accuracy_score(other[:B.nr][known],model.predict(b[:B.nr][known])))
    out=pd.DataFrame({'id':B.te.id});
    for j,c in enumerate(model.classes_):out[names[c]]=q[B.nr:,j]
    out.to_csv(B.out/'regime_probabilities.csv',index=False)
    av=B.anchors();proc=B.procedure();
    # Les offsets et weights suivants sont hypothèses explicites, pas estimés sur proxy.
    for t in 'VA':
        direct=B.teacher(t);experts=B.experts(t);global_score=aggregate(experts);lex=standardized(mean_pairs(av[t][k] for k in 'BH'));rhet=standardized(mean_pairs(av[t][k] for k in ('AFG' if t=='A' else 'FG')));semantic=aggregate({k:experts[k] for k in 'DEI'})
        definitions={'procedure': (semantic, -.6 if t=='A' else 0.), 'confrontation':(rhet,.5 if t=='A' else -.5),'gratitude':(combine(lex,rhet),.5 if t=='V' else 0.),'argumentation':(combine(lex,semantic),0.),'question':(combine(rhet,semantic),-.15 if t=='A' else 0.),'interjection':(rhet,.3 if t=='A' else 0.)}
        mix=[]
        for i,prob in enumerate([p,q]):
            mat=np.column_stack([definitions[names[c]][0][i]+definitions[names[c]][1] for c in model.classes_]);mix.append((prob*mat).sum(1))
        B.add('expert_global',t,global_score,'8 vues');B.add('regime_offsets',t,tuple(mix),'Experts par régime ; offsets a priori');B.add('regime_fusion',t,combine(global_score,tuple(mix),.35),'65% global + 35% régime')
        # Contrôle sans offsets : sépare la porte du décalage de niveau.
        no=[(prob*np.column_stack([definitions[names[c]][0][i] for c in model.classes_])).sum(1) for i,prob in enumerate([p,q])]
        B.add('regime_sans_offsets',t,tuple(no),'Porte seule, pas de décalage');B.add('teacher_direct',t,direct,'Contrôle direct')
    B.add_baseline()

POS=re.compile(r'\b(?:merci|bravo|excellent\w*|félicit\w*|heureux|espoir|succès|thank\w*|excellent|pleased|hope|success|wonderful)\b',re.I)
NEG=re.compile(r'\b(?:honte\w*|scandale\w*|inacceptable|inadmissible|échec|injustice|disaster\w*|shame\w*|unacceptable|failure|terrible|wrong)\b',re.I)
INT=re.compile(r'\b(?:très|absolument|extrêmement|urgent\w*|immédiatement|very|absolutely|extremely|urgent\w*|immediately|outrage\w*)\b',re.I)
def split_chunks(s,kind='words',size=40):
    if kind=='words':
        w=s.split();return [' '.join(w[i:i+size]) for i in range(0,len(w),size)] or ['']
    sentences=[x.strip() for x in re.findall(r'[^.!?]+[.!?]*|[.!?]+',s) if x.strip()];return sentences or ['']
def chunk_analysis(B,fit_max=12000):
    # Modèles documentaires extrapolés aux chunks : pas de NRC/GloVe par chunk prétendu.
    rng=np.random.default_rng(SEED);idx=rng.choice(len(B.fit_text),min(len(B.fit_text),fit_max),replace=False);texts=[B.fit_text[i] for i in idx];T={t:B.teacher(t)[0][idx] for t in 'VA'}
    models=[]
    for kind,params in [('word',dict(analyzer='word',ngram_range=(1,2),max_features=20000)),('char',dict(analyzer='char',ngram_range=(3,5),max_features=25000))]:
        vec=TfidfVectorizer(**params,min_df=2,sublinear_tf=True,dtype=np.float32);x=vec.fit_transform(texts);mods={t:Ridge(alpha=10,solver='lsqr').fit(x,T[t]) for t in 'VA'};models.append((vec,mods));del x
    def score_chunks(chunks):
        p={t:np.zeros(len(chunks)) for t in 'VA'}
        for vec,mods in models:
            x=vec.transform(chunks)
            for t in 'VA':p[t]+=mods[t].predict(x)/len(models)
        directV=np.array([(len(POS.findall(s))-len(NEG.findall(s)))/max(1,len(s.split())) for s in chunks]);directA=np.array([(s.count('!')+len(INT.findall(s))+len(NEG.findall(s)))/max(1,len(s.split())) for s in chunks]);return p,{'V':directV,'A':directA}
    def pool(v,w,t):
        # softmax operates on documentary pseudo-label scale ; fixed beta .5.
        return dict(mean=v.mean(),weighted=np.average(v,weights=w),extreme=np.quantile(v,.1 if t=='V' else .9),peak_end=(v[-1]+(v.min() if t=='V' else v.max()))/2,softmax=np.sum(v*softmax((-.5 if t=='V' else .5)*v)),last=v[-1],volatility=np.std(v),slope=(v[-1]-v[0])/max(1,len(v)-1))
    rows=[]
    # Only reference/eval chunks; fit documents used solely to learn sparse Students.
    for kind in ('words','sentences'):
        result=[]
        for start in range(0,len(B.other_text),128):
            docs=B.other_text[start:start+128];groups=[split_chunks(s,kind) for s in docs];flat=[s for group in groups for s in group];pp,dd=score_chunks(flat);pos=0
            for group in groups:
                n=len(group);w=np.array([max(1,len(s.split())) for s in group],float);row={'n_chunks':n}
                for family,vals in [('student',pp),('markers',dd)]:
                    for t in 'VA':
                        d=pool(vals[t][pos:pos+n],w,t)
                        for k,v in d.items():row[f'{family}_{t}_{k}']=v
                pos+=n;result.append(row)
            if start%2048==0:print(kind,start,'/',len(B.other_text),flush=True)
        frame=pd.DataFrame(result);frame.iloc[B.nr:].assign(id=B.te.id.to_numpy()).to_csv(B.out/f'chunk_features_{kind}.csv',index=False)
        for t in 'VA':
            for family in ('student','markers'):
                for poolname in ('mean','weighted','extreme','peak_end','softmax','last'):
                    B.add(f'{kind}_{family}_{poolname}',t,frame[f'{family}_{t}_{poolname}'].to_numpy()[B.nr:],'Agrégation de scores de chunks alternatifs')
            # Fusion avec toutes les vues documentaires ; normalisation sur ref avant fusion.
            ex=aggregate(B.experts(t));v=frame[f'student_{t}_weighted'].to_numpy();_,v=zpair(v[:B.nr],v);_,global_p=zpair(ex[1][:B.nr],ex[1]);B.add(f'{kind}_fusion_document',t,(.7*global_p+.3*v)[B.nr:],'70% huit vues documentaires + 30% chunks')
    B.add_baseline()
