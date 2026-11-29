"""From-scratch neural pretexts and unsupervised latents. Frozen ridge probes only."""
import sys,copy,json,time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from common import *

torch.set_num_threads(4);torch.manual_seed(SEED);np.random.seed(SEED)
torch.backends.cuda.matmul.allow_tf32=True
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
x,cols,meta,ix,y,folds=load();X=torch.as_tensor(np.array(x),device=DEVICE)
families=json.loads((P/'families.json').read_text())
family_names=sorted(set(families.values()))
fam_idx=[torch.tensor([i for i,c in enumerate(cols) if families[c]==f],device=DEVICE) for f in family_names]
weights=np.array([1/sum(families[c2]==families[c] for c2 in cols) for c in cols],np.float32);weights*=len(weights)/weights.sum()
WEIGHTS=torch.tensor(weights,device=DEVICE)
indices=np.random.default_rng(SEED).permutation(len(X));vi=torch.tensor(indices[:20000],device=DEVICE);tr=torch.tensor(indices[20000:],device=DEVICE)

class Net(nn.Module):
    def __init__(self,ni,no,k=32,vae=False):
        super().__init__();self.vae=vae
        self.encoder=nn.Sequential(nn.Linear(ni,256),nn.GELU(),nn.Linear(256,k*(2 if vae else 1)))
        self.decoder=nn.Sequential(nn.Linear(k,256),nn.GELU(),nn.Linear(256,no))
    def encode(self,x):
        h=self.encoder(x);return h.chunk(2,-1)[0] if self.vae else h
    def forward(self,x):
        h=self.encoder(x);kl=x.new_tensor(0.)
        if self.vae:
            mu,lv=h.chunk(2,-1);lv=lv.clamp(-8,8);h=mu+torch.randn_like(mu)*torch.exp(.5*lv) if self.training else mu
            kl=-.5*(1+lv-mu.square()-lv.exp()).mean()
        return self.decoder(h),kl

def extract(m,inputs):
    m.eval();out=[]
    with torch.no_grad():
        for i in range(0,len(inputs),16384):out.append(m.encode(inputs[i:i+16384]).cpu().numpy())
    return np.concatenate(out)

def corruption(a,mode):
    if mode=='denoise':return a*(torch.rand_like(a)>.3)+.05*torch.randn_like(a)
    if mode=='family':
        a=a.clone();f=torch.randint(len(fam_idx),(len(a),),device=DEVICE)
        for j,idx in enumerate(fam_idx):
            rows=torch.where(f==j)[0];a[rows[:,None],idx[None,:]]=0
        return a*(torch.rand_like(a)>.1)
    return a

def run(name,inp,out,k=32,mode='plain',vae=False,epochs=10):
    torch.manual_seed(SEED)
    inputs=X[:,inp] if inp is not None else X;targets=X[:,out] if out is not None else X
    m=Net(inputs.shape[1],targets.shape[1],k,vae).to(DEVICE)
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001)
    train_ids=tr;valid_ids=vi
    if name.startswith('ssl_fr_'):
        is_fr=torch.tensor(meta.source.isin(['assemblee','senat']).to_numpy(),device=DEVICE)
        train_ids=tr[is_fr[tr]];valid_ids=vi[is_fr[vi]]
    w=WEIGHTS if out is None else torch.ones(targets.shape[1],device=DEVICE)
    best=float('inf');beststate=None;wait=0;logs=[];start=time.time()
    for epoch in range(epochs):
        m.train();order=train_ids[torch.randperm(len(train_ids),device=DEVICE)];total=0
        for ids in order.split(4096):
            a=inputs[ids];b=targets[ids];noisy=corruption(a,mode)
            pred,kl=m(noisy);loss=((pred-b).square()*w).mean()+(.01*kl if vae else 0)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();total+=loss.item()*len(ids)
        m.eval()
        with torch.no_grad():
            pred,kl=m(inputs[valid_ids]);val=float((((pred-targets[valid_ids]).square()*w).mean()+(.01*kl if vae else 0)).item())
        logs.append(dict(epoch=epoch+1,train=total/len(train_ids),validation=val))
        print(name,logs[-1],round(time.time()-start,1),flush=True)
        if val<best*.999:best=val;beststate=copy.deepcopy(m.state_dict());wait=0
        else:wait+=1
        if wait>=3:break
    m.load_state_dict(beststate)
    torch.save(dict(state=beststate,input_indices=inp,target_indices=out,latent=k,vae=vae,mode=mode,logs=logs,training_rows=len(train_ids),validation_rows=len(valid_ids)),OUT/f'{name}.pt')
    z=extract(m,inputs);save_rep(name,z);probe(name,z,ix,y,folds,learning_curve=True)
    if out is not None:
        m.eval();outputs=[]
        with torch.no_grad():
            for i in range(0,len(inputs),16384):outputs.append(m(inputs[i:i+16384])[0].cpu().numpy())
        p=np.concatenate(outputs)
        if p.shape[1]<=64:save_rep(name+'_predicted_features',p)
        probe(name+'_predicted_features',p,ix,y,folds)
        targets_np=targets[valid_ids].cpu().numpy();pred_np=p[valid_ids.cpu().numpy()]
        r2=1-((pred_np-targets_np)**2).sum(0)/np.maximum(((targets_np-targets_np.mean(0))**2).sum(0),1e-8)
        (P/f'{name}_pretext_metrics.json').write_text(json.dumps(dict(targets=[cols[i] for i in out],r2=r2.tolist()),indent=2))
        if 'nrc_V_mean' in [cols[i] for i in out]:
            sel=[out.index(cols.index(c)) for c in ('nrc_V_mean','nrc_A_mean')]
            record('zero_shot_'+name,p[ix['test']][:,sel],p[ix['manual']][:,sel],dict(type='NRC_pretext_no_manual_labels'))
        if 'exclamation_present' in [cols[i] for i in out]:
            # Explicit heuristic orientation, fixed before any proxy evaluation.
            names=[cols[i] for i in out];v=p[:,names.index('en_positive_frame_density')]-p[:,names.index('en_negative_frame_density')]
            a=p[:,names.index('exclamation_present')];both=np.column_stack([v,a])
            record('zero_shot_'+name,both[ix['test']],both[ix['manual']],dict(type='punctuation_frame_pretext_no_manual_labels'))
    del inputs,targets,m;torch.cuda.empty_cache()

g=[i for i,c in enumerate(cols) if c.startswith('glove_')]
sem=[i for i,c in enumerate(cols) if c.startswith(('glove_','tfidf_svd_'))]
b=[i for i,c in enumerate(cols) if c.startswith('nrc_')]
style_names=['exclamation_present','question_present','en_negation_density','en_thanks_density','en_positive_frame_density','en_negative_frame_density','en_confrontation_density','en_cooperation_density','en_intensifier_density','en_hedging_density','en_certainty_density','uppercase_word_fraction']
tasks=[
 ('ssl_glove_to_nrc',g,b,16,'plain',False),
 ('ssl_semantics_to_nrc_context',sem,[i for i,c in enumerate(cols) if c.startswith(('nrc_','ctx_'))],32,'denoise',False),
 ('ssl_semantics_to_punctuation_style',sem,[cols.index(c) for c in style_names],16,'denoise',False),
 ('ae32',None,None,32,'plain',False),
 ('dae32',None,None,32,'denoise',False),
 ('dae16',None,None,16,'denoise',False),
 ('family_mask_ae32',None,None,32,'family',False),
 ('vae32',None,None,32,'denoise',True),
 ('ae64',None,None,64,'plain',False),
 ('dae64',None,None,64,'denoise',False),
 ('ssl_semantics_to_all_derived',sem,[i for i,c in enumerate(cols) if not c.startswith(('glove_','tfidf_svd_','char_tfidf_svd_'))],64,'denoise',False),
 ('ssl_fr_semantics_to_punctuation_style',sem,[cols.index(c) for c in style_names],16,'denoise',False),
]
selected=sys.argv[1:] or [a[0] for a in tasks]
for args in tasks:
    if args[0] in selected:run(*args)

if 'scarf32' in selected or not sys.argv[1:]:
    torch.manual_seed(SEED);m=Net(X.shape[1],64,32).to(DEVICE);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001)
    start=time.time();logs=[]
    for epoch in range(5):
        m.train();total=0;order=tr[torch.randperm(len(tr),device=DEVICE)]
        for ids in order.split(1024):
            a=X[ids];other=X[torch.randint(len(X),(len(ids),),device=DEVICE)]
            corrupted=torch.where(torch.rand_like(a)<.4,other,a)
            z1=F.normalize(m.decoder(m.encode(a)),dim=1);z2=F.normalize(m.decoder(m.encode(corrupted)),dim=1)
            logits=z1@z2.T/.2;lab=torch.arange(len(ids),device=DEVICE)
            loss=(F.cross_entropy(logits,lab)+F.cross_entropy(logits.T,lab))/2
            opt.zero_grad(set_to_none=True);loss.backward();opt.step();total+=loss.item()*len(ids)
        logs.append(dict(epoch=epoch+1,loss=total/len(tr)));print('scarf32',logs[-1],round(time.time()-start,1),flush=True)
    torch.save(dict(state=m.state_dict(),logs=logs),OUT/'scarf32.pt')
    z=extract(m,X);save_rep('scarf32',z);probe('scarf32',z,ix,y,folds,learning_curve=True)
print('NEURAL COMPLETE',flush=True)
