"""Train feature-target models and label-free latents. Never opens labels.parquet.

Run on the GPU: python train_representations.py --stage tabular|tokens
All weights are fitted here using dataset features/text only. Cached translated
TF-IDF and text views are marked explicitly, since they need a rules decision.
"""
from pathlib import Path
import argparse, json, time, pickle, re, os, random
from collections import Counter
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import joblib

P=Path(__file__).resolve().parent
SEED=20261128
torch.set_num_threads(int(os.environ.get('SSL_THREADS','6')))
torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
torch.backends.cuda.matmul.allow_tf32=True
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
LOG=[]

def read_frame(name):
    f=P/name
    return pd.read_pickle(f.with_suffix('.pkl')) if f.with_suffix('.pkl').exists() else pd.read_parquet(f)

def note(**kw):
    LOG.append(kw); print(json.dumps(kw),flush=True)
    (P/'training_diagnostics.json').write_text(json.dumps(LOG,indent=2))

def family(c):
    if c.startswith('glove_'): return 'D'
    if c.startswith('nrc_'): return 'B'
    if c.startswith('char_tfidf'): return 'I'
    if c.startswith('tfidf'): return 'E'
    if c.startswith('native_'): return 'F'
    if c.startswith('en_'): return 'G'
    if c.startswith('ctx_'): return 'H'
    return 'A'

def scale(x,y):
    med=np.nanmedian(x,axis=0)
    x=np.where(np.isfinite(x),x,med).astype('float32')
    y=np.where(np.isfinite(y),y,med).astype('float32')
    mu=x.mean(0); sd=x.std(0); sd=np.maximum(sd,1e-4)
    return np.clip((x-mu)/sd,-8,8),np.clip((y-mu)/sd,-8,8),(med,mu,sd)

def store(name,u,e):
    np.savez_compressed(P/'representations'/f'{name}.npz',u=np.asarray(u,dtype='float32'),e=np.asarray(e,dtype='float32'))
    print('stored',name,np.shape(u),flush=True)

class AE(nn.Module):
    def __init__(self,d,z,variational=False):
        super().__init__(); self.variational=variational
        self.enc=nn.Sequential(nn.Linear(d,192),nn.GELU(),nn.Linear(192,96),nn.GELU())
        self.z=nn.Linear(96,z); self.logvar=nn.Linear(96,z) if variational else None
        self.dec=nn.Sequential(nn.Linear(z,96),nn.GELU(),nn.Linear(96,192),nn.GELU(),nn.Linear(192,d))
    def encode(self,x): return self.z(self.enc(x))
    def forward(self,x):
        h=self.enc(x); z=self.z(h); kl=z.new_zeros(())
        if self.variational:
            lv=self.logvar(h).clamp(-8,8); kl=.5*(z.square()+lv.exp()-1-lv).mean()
            z=z+torch.randn_like(z)*(.5*lv).exp() if self.training else z
        return self.dec(z),kl

class GroupTransformer(nn.Module):
    def __init__(self,groups,z=32):
        super().__init__(); self.groups=groups
        self.proj=nn.ModuleList([nn.Linear(len(g),64) for g in groups])
        self.pos=nn.Parameter(torch.randn(1,len(groups),64)*.02)
        self.trans=nn.TransformerEncoder(nn.TransformerEncoderLayer(64,4,128,.1,batch_first=True,norm_first=True),2,enable_nested_tensor=False)
        self.toz=nn.Linear(64,z)
        self.dec=nn.Sequential(nn.Linear(z,128),nn.GELU(),nn.Linear(128,sum(map(len,groups))))
    def encode(self,x):
        tok=torch.stack([p(x[:,g]) for p,g in zip(self.proj,self.groups)],1)+self.pos
        return self.toz(self.trans(tok).mean(1))
    def forward(self,x): return self.dec(self.encode(x)),x.new_zeros(())

def fit_ae(name,x,e,z=32,mode='plain',groups=None,epochs=20):
    t=time.time(); torch.manual_seed(SEED)
    net=(GroupTransformer(groups,z) if mode=='transformer' else AE(x.shape[1],z,mode=='vae')).to(DEVICE)
    tx=torch.tensor(x,device=DEVICE); te=torch.tensor(e,device=DEVICE)
    n=len(x); perm=np.random.default_rng(SEED).permutation(n); hold=perm[:max(1000,n//20)]; train=perm[len(hold):]
    weight=np.ones(x.shape[1],dtype='float32')
    if groups is not None:
        for g in groups: weight[g]=x.shape[1]/(len(groups)*len(g))
    wt=torch.tensor(weight,device=DEVICE)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1e-4)
    best=float('inf'); state=None; stale=0
    for ep in range(epochs):
        net.train(); losses=[]
        for ids in np.array_split(np.random.permutation(train),max(1,len(train)//1024)):
            b=tx[ids]; inp=b
            if mode in ['denoise','group','transformer']:
                mask=torch.rand_like(b)<.25
                if mode in ['group','transformer']:
                    for g in groups:
                        mask[:,g] |= (torch.rand(len(b),1,device=DEVICE)<.25)
                inp=b.masked_fill(mask,0)+torch.randn_like(b)*.03
            pred,kl=net(inp)
            loss=((pred-b).square()*wt).mean()+(.01*kl if mode=='vae' else 0)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),5); opt.step(); losses.append(loss.item())
        net.eval()
        with torch.no_grad():
            h=tx[hold]; inp=h
            if mode!='plain' and mode!='vae':
                gen=torch.Generator(device=DEVICE).manual_seed(SEED)
                inp=h.masked_fill(torch.rand(h.shape,device=DEVICE,generator=gen)<.3,0)
            vl=(((net(inp)[0]-h).square()*wt).mean()).item()
        if vl<best-1e-4:
            best=vl; state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}; stale=0
        else: stale+=1
        if ep%5==0: print(name,ep,round(np.mean(losses),4),round(vl,4),flush=True)
        if stale>=4: break
    net.load_state_dict(state); net.eval()
    def enc(t):
        with torch.no_grad(): return torch.cat([net.encode(b).cpu() for b in t.split(4096)]).numpy()
    store(name,enc(tx),enc(te)); torch.save(state,P/'models'/f'{name}.pt')
    note(model=name,pretext_holdout_loss=best,epochs=ep+1,seconds=time.time()-t,latent=z)

class Predictor(nn.Module):
    def __init__(self,d,o):
        super().__init__(); self.enc=nn.Sequential(nn.Linear(d,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,32),nn.GELU())
        self.head=nn.Linear(32,o)
    def forward(self,x): return self.head(self.enc(x))

def weak_mlp(name,x,e,y,ye,epochs=20):
    t=time.time(); torch.manual_seed(SEED)
    net=Predictor(x.shape[1],y.shape[1]).to(DEVICE)
    tx=torch.tensor(x,device=DEVICE); ty=torch.tensor(y,device=DEVICE); te=torch.tensor(e,device=DEVICE)
    p=np.random.default_rng(SEED).permutation(len(x)); ho=p[:len(x)//20]; tr=p[len(ho):]
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    best=float('inf'); state=None; stale=0
    for ep in range(epochs):
        net.train()
        for ids in np.array_split(np.random.permutation(tr),max(1,len(tr)//1024)):
            loss=F.mse_loss(net(tx[ids]),ty[ids]); opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): vl=F.mse_loss(net(tx[ho]),ty[ho]).item()
        if vl<best-1e-4: best=vl;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};stale=0
        else: stale+=1
        if stale>=4: break
    net.load_state_dict(state);net.eval()
    def predict(t,latent=False):
        with torch.no_grad(): return torch.cat([(net.enc(b) if latent else net(b)).cpu() for b in t.split(4096)]).numpy()
    pu,pe=predict(tx),predict(te)
    store(name+'_targets',pu,pe);store(name+'_latent32',predict(tx,True),predict(te,True))
    torch.save(state,P/'models'/f'{name}.pt')
    note(model=name,pretext_holdout_loss=best,epochs=ep+1,seconds=time.time()-t)
    return pu,pe

def tabular():
    u=read_frame('unlabeled.parquet');e=read_frame('eval_features.parquet')
    cols=json.loads((P/'data_manifest.json').read_text())['numeric_columns']
    us=read_frame('unlabeled_svd.parquet'); es=read_frame('eval_svd.parquet')
    assert np.array_equal(u.id,us.id) and np.array_equal(e.id,es.id)
    scols=[c for c in us if c!='id']; allcols=cols+scols
    xu=np.column_stack([u[cols].values,us[scols].values]);xe=np.column_stack([e[cols].values,es[scols].values])
    x,ev,scaler=scale(xu,xe)
    joblib.dump(dict(columns=allcols,scaler=scaler),P/'models'/'scaler.joblib')
    fam=np.array([family(c) for c in allcols]); groups=[np.flatnonzero(fam==f).tolist() for f in sorted(set(fam))]
    d=np.flatnonzero(fam=='D');b=np.flatnonzero(fam=='B');sv=np.flatnonzero(np.isin(fam,['E','I']))
    raw=np.flatnonzero(~np.isin(fam,['E','I']))
    for name,ind in [('raw214',raw),('all342',np.arange(x.shape[1])),('glove50',d),('nrc32',b),('svd128_cached_translation',sv)]:
        store(name,x[:,ind],ev[:,ind])
    # Source+length exposes how much a model can gain without semantic content.
    src=pd.get_dummies(pd.concat([u.source,e.source]),dtype=float).values
    length=[allcols.index(c) for c in ['log_n_words','log_n_characters','log_n_sentences']]
    store('source_length',np.column_stack([x[:,length],src[:len(u)]]),np.column_stack([ev[:,length],src[len(u):]]))
    rng=np.random.default_rng(SEED);r=rng.normal(size=(x.shape[1],32))/np.sqrt(32)
    store('random_projection32',x@r,ev@r)
    for z in [16,32,64]:
        t=time.time();p=PCA(z,random_state=SEED).fit(x);store(f'pca{z}',p.transform(x),p.transform(ev));joblib.dump(p,P/'models'/f'pca{z}.joblib')
        note(model=f'pca{z}',variance=float(p.explained_variance_ratio_.sum()),seconds=time.time()-t)
    km=MiniBatchKMeans(32,batch_size=4096,n_init=3,random_state=SEED).fit(x)
    store('kmeans_distance32',km.transform(x),km.transform(ev));joblib.dump(km,P/'models'/'kmeans32.joblib')
    # CCA via regularized whitening, fitted solely on paired unlabeled views.
    a=x[:,np.r_[d,sv]]; v=x[:,np.flatnonzero(np.isin(fam,['B','F','G','H']))]
    aa=ev[:,np.r_[d,sv]];vv=ev[:,np.flatnonzero(np.isin(fam,['B','F','G','H']))]
    def white(a):
        q,w=np.linalg.eigh(a.T@a/len(a)+np.eye(a.shape[1])*.1)
        return (w/np.sqrt(np.maximum(q,1e-8)))@w.T
    wa,wb=white(a),white(v);l,s,r=np.linalg.svd(wa@(a.T@v/len(a))@wb,full_matrices=False)
    store('cca32_semantic_view',a@wa@l[:,:32],aa@wa@l[:,:32])
    store('cca32_both_views',np.column_stack([a@wa@l[:,:16],v@wb@r.T[:,:16]]),np.column_stack([aa@wa@l[:,:16],vv@wb@r.T[:,:16]]))
    note(model='cca',canonical_correlations=s[:32].tolist())
    # Fixed feature prediction tasks. The punctuation-safe input is GloVe or WORD
    # SVD only: all character SVD and supplied derived scalar features are excluded.
    word=np.flatnonzero(fam=='E')
    pcols=['exclamation_present','question_present','native_applause_cue','native_laughter_cue','interruption_cue_present']
    pi=np.array([allcols.index(c) for c in pcols])
    for name,ind,tgt in [('glove_to_nrc',d,b),('wordsvd_to_nrc',word,b),
                         ('semantic_to_nrc',np.r_[d,word],b),('semantic_to_punctuation',np.r_[d,word],pi),
                         ('semantic_to_context',np.r_[d,word],np.flatnonzero(fam=='H'))]:
        model=Ridge(alpha=100).fit(x[:,ind],x[:,tgt]);pu=model.predict(x[:,ind]);pe=model.predict(ev[:,ind])
        store(name+'_ridge_targets',pu,pe);joblib.dump(model,P/'models'/f'{name}_ridge.joblib')
        note(model=name+'_ridge',target_columns=[allcols[i] for i in tgt],eval_pretext_mse=float(np.mean((pe-ev[:,tgt])**2)))
        if name in ['glove_to_nrc','semantic_to_nrc','semantic_to_punctuation','semantic_to_context']:
            weak_mlp(name+'_mlp',x[:,ind],ev[:,ind],x[:,tgt],ev[:,tgt])
    for name,z,mode in [('ae16',16,'plain'),('ae32',32,'plain'),('ae64',64,'plain'),
                         ('dae16',16,'denoise'),('dae32',32,'denoise'),('group_dae32',32,'group'),
                         ('vae32',32,'vae'),('family_transformer32',32,'transformer')]:
        fit_ae(name,x,ev,z,mode,groups,epochs=25 if mode=='transformer' else 20)
    # Clean native feature-only AE, controlling for the translated SVD cache.
    rg=[np.flatnonzero(fam[raw]==f).tolist() for f in sorted(set(fam[raw]))]
    fit_ae('native_raw_dae32',x[:,raw],ev[:,raw],32,'group',rg,20)

class TokenNet(nn.Module):
    def __init__(self,weights,out,kind):
        super().__init__();self.kind=kind
        self.emb=nn.Embedding.from_pretrained(torch.tensor(weights),freeze=False,padding_idx=0)
        self.proj=nn.Linear(50,64); self.pos=nn.Parameter(torch.randn(1,128,64)*.01)
        if kind=='transformer':
            self.seq=nn.TransformerEncoder(nn.TransformerEncoderLayer(64,4,128,.1,batch_first=True,norm_first=True),2,enable_nested_tensor=False)
        elif kind=='cnn': self.seq=nn.Sequential(nn.Conv1d(64,64,3,padding=1),nn.GELU(),nn.Conv1d(64,64,3,padding=1),nn.GELU())
        else: self.seq=nn.Sequential(nn.Linear(64,64),nn.GELU(),nn.Linear(64,64),nn.GELU())
        self.lat=nn.Linear(128,32);self.head=nn.Linear(32,out)
    def encode(self,ids):
        mask=ids.ne(0);h=self.proj(self.emb(ids))
        if self.kind=='transformer': h=self.seq(h+self.pos[:,:ids.shape[1]],src_key_padding_mask=~mask)
        elif self.kind=='cnn': h=self.seq(h.transpose(1,2)).transpose(1,2)
        else: h=self.seq(h)
        mean=(h*mask.unsqueeze(-1)).sum(1)/mask.sum(1).clamp_min(1).unsqueeze(1)
        mx=h.masked_fill(~mask.unsqueeze(-1),-1e4).max(1).values
        return self.lat(torch.cat([mean,mx],1))
    def forward(self,x): return self.head(self.encode(x))

def tokens():
    t=time.time()
    u=read_frame('unlabeled.parquet');e=read_frame('eval_features.parquet')
    # Strip ALL punctuation before tokenization. Native text, no translations.
    pat=re.compile(r"\b[^\W\d_]+(?:['’][^\W\d_]+)?\b",re.UNICODE)
    def tok(s): return pat.findall(str(s).casefold())
    # A bounded 80k subset makes this experiment replicable on a single GPU.
    n_tokens=80000 if DEVICE=='cuda' else 30000
    picked=np.random.default_rng(SEED).permutation(len(u))[:n_tokens]
    u=u.iloc[picked].reset_index(drop=True)
    sel=np.arange(len(u))
    ut=[tok(s) for s in u.clean_text];et=[tok(s) for s in e.clean_text]
    counts=Counter(w for i in sel for w in ut[i]);words=[w for w,n in counts.most_common(40000) if n>=3]
    vocab={w:i+2 for i,w in enumerate(words)}
    def ids(ts):
        a=np.zeros((len(ts),128),dtype='int64')
        for i,ws in enumerate(ts):
            # Preserve both opening and closing context on long speeches.
            ws=ws if len(ws)<=128 else ws[:64]+ws[-64:]
            a[i,:max(1,len(ws))]=[vocab.get(w,1) for w in ws] or [1]
        return a
    ui,ei=ids(ut),ids(et)
    gv=pickle.load(open(P/'glove_vocab.pkl','rb'));gw=np.load(P/'glove50.npy')
    weights=np.random.default_rng(SEED).normal(0,.12,(len(vocab)+2,50)).astype('float32'); weights[0]=0
    hits=0
    for w,i in vocab.items():
        if w in gv: weights[i]=gw[gv[w]];hits+=1
    # Multi-task feature prediction, with 32 affect statistics and five punctuation cues.
    cols=[c for c in u if c.startswith('nrc_')]+['exclamation_present','question_present','native_applause_cue','native_laughter_cue','interruption_cue_present']
    y,ye,sc=scale(u[cols].values,e[cols].values)
    joblib.dump(dict(vocab=vocab,target_columns=cols,scaler=sc,max_tokens=128),P/'models'/'native_token_vocab.joblib')
    store('native_token_glove_mean',np.array([weights[row[row>0]].mean(0) for row in ui]),np.array([weights[row[row>0]].mean(0) for row in ei]))
    note(model='token_data',n_pretrain=len(sel),vocab=len(vocab),glove_vocab_fraction=hits/len(vocab),seconds=time.time()-t)
    for kind in ['deepsets','cnn','transformer']:
        t=time.time();torch.manual_seed(SEED)
        net=TokenNet(weights,len(cols),kind).to(DEVICE)
        tx=torch.tensor(ui,device=DEVICE);te=torch.tensor(ei,device=DEVICE);ty=torch.tensor(y,device=DEVICE)
        ho=sel[:4000];tr=sel[4000:];opt=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.001)
        best=float('inf');state=None;stale=0
        for ep in range(10 if DEVICE=='cuda' else 6):
            net.train();ls=[]
            for ind in np.array_split(np.random.permutation(tr),max(1,len(tr)//256)):
                inp=tx[ind].clone();inp[(torch.rand(inp.shape,device=DEVICE)<.15)&inp.ne(0)]=1
                loss=F.mse_loss(net(inp),ty[ind]);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2);opt.step();ls.append(loss.item())
            net.eval()
            with torch.no_grad(): vl=np.mean([F.mse_loss(net(tx[ids]),ty[ids]).item() for ids in np.array_split(ho,16)])
            print('native_token',kind,ep,round(np.mean(ls),4),round(vl,4),flush=True)
            if vl<best-1e-4:best=vl;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};stale=0
            else:stale+=1
            if stale>=3:break
        net.load_state_dict(state);net.eval()
        def enc(t,head=False):
            with torch.no_grad(): return torch.cat([(net(b) if head else net.encode(b)).cpu() for b in t.split(512)]).numpy()
        # Probes need only evaluation representations. Predicting the entire
        # unlabeled corpus with a sequence model adds no evaluation information.
        store('native_token_'+kind+'32',enc(tx[:10000]),enc(te));store('native_token_'+kind+'_targets',enc(tx[:10000],True),enc(te,True))
        torch.save(state,P/'models'/('native_token_'+kind+'.pt'))
        note(model='native_token_'+kind,pretext_holdout_loss=best,epochs=ep+1,seconds=time.time()-t)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['tabular','tokens'],default='tabular');args=ap.parse_args()
    (P/'models').mkdir(exist_ok=True);(P/'representations').mkdir(exist_ok=True)
    if (P/'training_diagnostics.json').exists():LOG=json.loads((P/'training_diagnostics.json').read_text())
    with threadpool_limits(limits=int(os.environ.get('SSL_THREADS','6'))):
        tabular() if args.stage=='tabular' else tokens()
