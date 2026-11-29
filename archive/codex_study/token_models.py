"""DeepSets denoising reconstruction and lexical pretext, using frozen GloVe50."""
import copy,time,json
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from common import *
torch.set_num_threads(4);torch.manual_seed(SEED);torch.backends.cuda.matmul.allow_tf32=True
x,cols,meta,ix,y,folds=load();device='cuda'
tokens=torch.tensor(np.load(P/'token_ids64.npy'),device=device,dtype=torch.int32)
emb=torch.tensor(np.load(P/'assets'/'glove50.npy'),device=device)
mom=np.load(P/'token_moments.npy',mmap_mode='r')
probe('token_mean50',mom[:,:50],ix,y,folds)
probe('token_moments200',mom,ix,y,folds,learning_curve=True)
idx=[i for i,c in enumerate(cols) if c.startswith(('nrc_','ctx_'))]
targets={'token_dae32':np.asarray(mom[:,:100]),'token_nrc32':np.asarray(x[:,idx])}
order=np.random.default_rng(SEED).permutation(len(tokens));train=torch.tensor(order[20000:],device=device);valid=torch.tensor(order[:20000],device=device)
class SetNet(nn.Module):
    def __init__(self,no):
        super().__init__();self.phi=nn.Sequential(nn.Linear(50,64),nn.GELU(),nn.Linear(64,32),nn.GELU())
        self.rho=nn.Sequential(nn.Linear(64,64),nn.GELU(),nn.Linear(64,32))
        self.decoder=nn.Sequential(nn.Linear(32,128),nn.GELU(),nn.Linear(128,no))
    def encode(self,ids,drop=0):
        mask=ids!=0
        if drop:mask=mask&(torch.rand_like(ids,dtype=torch.float32)>drop)
        h=self.phi(emb[ids.long()]);count=mask.sum(1,keepdim=True).clamp(min=1)
        mean=(h*mask[:,:,None]).sum(1)/count
        mx=h.masked_fill(~mask[:,:,None],-1e4).max(1).values
        mx=torch.where(mask.any(1)[:,None],mx,torch.zeros_like(mx))
        return self.rho(torch.cat([mean,mx],1))
    def forward(self,ids,drop=0):return self.decoder(self.encode(ids,drop))

for name,target in targets.items():
    sc=StandardScaler().fit(target);target=np.clip(sc.transform(target),-8,8).astype(np.float32);Y=torch.tensor(target,device=device)
    model=SetNet(Y.shape[1]).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    best=float('inf');beststate=None;wait=0;logs=[];start=time.time()
    for epoch in range(7):
        model.train();total=0
        for ids in train[torch.randperm(len(train),device=device)].split(2048):
            pred=model(tokens[ids],.25);loss=F.mse_loss(pred,Y[ids]);opt.zero_grad(set_to_none=True);loss.backward();opt.step();total+=loss.item()*len(ids)
        model.eval()
        with torch.no_grad():
            losses=[F.mse_loss(model(tokens[ids]),Y[ids]).item()*len(ids) for ids in valid.split(2048)]
        val=sum(losses)/len(valid);logs.append(dict(epoch=epoch+1,train=total/len(train),validation=val))
        print(name,logs[-1],round(time.time()-start,1),flush=True)
        if val<best*.999:best=val;beststate=copy.deepcopy(model.state_dict());wait=0
        else:wait+=1
        if wait>=2:break
    model.load_state_dict(beststate);model.eval();zz=[]
    with torch.no_grad():
        for ids in tokens.split(4096):zz.append(model.encode(ids).cpu().numpy())
    z=np.concatenate(zz);save_rep(name,z);probe(name,z,ix,y,folds,learning_curve=True)
    torch.save(dict(state=beststate,target_scaler=sc,logs=logs,architecture='SetNet 50->64->32 token phi; mean+max; 64->64->32 rho'),OUT/f'{name}.pt')
print('TOKEN MODELS COMPLETE',flush=True)
