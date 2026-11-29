"""Native token masking with frozen GloVe/random token-vector reconstruction.

No feature targets, proxy labels, translation model, or external sequence-model
weights are used. Regression targets are frozen to prevent embedding collapse.
"""
from pathlib import Path
import json,re,pickle,time
import numpy as np,pandas as pd,torch,joblib
from torch import nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
from train_representations import read_frame,SEED,store
P=Path(__file__).resolve().parent

class MaskedTokens(nn.Module):
    def __init__(self,w):
        super().__init__();self.emb=nn.Embedding.from_pretrained(torch.tensor(w),freeze=True,padding_idx=0)
        self.proj=nn.Linear(50,64);self.pos=nn.Parameter(torch.randn(1,64,64)*.01)
        self.seq=nn.TransformerEncoder(nn.TransformerEncoderLayer(64,4,128,.1,batch_first=True,norm_first=True),2,enable_nested_tensor=False)
        self.dec=nn.Linear(64,50)
    def hidden(self,ids):
        return self.seq(self.proj(self.emb(ids))+self.pos,src_key_padding_mask=ids.eq(0))
    def encode(self,ids):
        mask=ids.ne(0);h=self.hidden(ids)
        mean=(h*mask.unsqueeze(-1)).sum(1)/mask.sum(1).clamp_min(1).unsqueeze(1)
        mx=h.masked_fill(~mask.unsqueeze(-1),-1e4).max(1).values
        return torch.cat([mean,mx],1)

def main():
    t=time.time();torch.manual_seed(SEED);torch.set_num_threads(2)
    u=read_frame('unlabeled.parquet');e=read_frame('eval_features.parquet')
    pick=np.random.default_rng(SEED).permutation(len(u))[:30000];u=u.iloc[pick].reset_index(drop=True)
    vocab=joblib.load(P/'models/native_token_vocab.joblib')['vocab']
    pat=re.compile(r"\b[^\W\d_]+(?:['’][^\W\d_]+)?\b",re.UNICODE)
    def ids(texts):
        a=np.zeros((len(texts),64),dtype='int64')
        for i,s in enumerate(texts):
            ws=pat.findall(str(s).casefold());ws=ws if len(ws)<=64 else ws[:32]+ws[-32:]
            a[i,:max(1,len(ws))]=[vocab.get(w,1) for w in ws] or [1]
        return a
    ui,ei=ids(u.clean_text),ids(e.clean_text)
    gv=pickle.load(open(P/'glove_vocab.pkl','rb'));gw=np.load(P/'glove50.npy')
    weights=np.random.default_rng(SEED).normal(0,.12,(len(vocab)+2,50)).astype('float32')
    for w,i in vocab.items():
        if w in gv:weights[i]=gw[gv[w]]
    weights=(weights-weights.mean(1,keepdims=True))/np.maximum(weights.std(1,keepdims=True),1e-3);weights[0]=0
    net=MaskedTokens(weights);tx=torch.tensor(ui);te=torch.tensor(ei)
    opt=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.001)
    rng=np.random.default_rng(SEED);p=rng.permutation(len(ui));ho=p[:2000];tr=p[2000:]
    losses=[];best=float('inf');state=None
    for ep in range(5):
        net.train();ls=[]
        for ii in np.array_split(rng.permutation(tr),len(tr)//128):
            original=tx[ii];mask=(torch.rand(original.shape)<.2)&original.ne(0)
            inp=original.masked_fill(mask,1);target=net.emb(original)
            loss=F.mse_loss(net.dec(net.hidden(inp))[mask],target[mask])
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2);opt.step();ls.append(loss.item())
        net.eval()
        with torch.no_grad():
            gen=torch.Generator().manual_seed(SEED);vl=[]
            for ii in np.array_split(ho,16):
                orig=tx[ii];mask=(torch.rand(orig.shape,generator=gen)<.2)&orig.ne(0)
                vl.append(F.mse_loss(net.dec(net.hidden(orig.masked_fill(mask,1)))[mask],net.emb(orig)[mask]).item())
        v=float(np.mean(vl));losses.append(dict(epoch=ep,train=float(np.mean(ls)),holdout=v))
        print('masked_token',losses[-1],flush=True)
        if v<best:best=v;state={k:v.detach().clone() for k,v in net.state_dict().items()}
    net.load_state_dict(state);net.eval()
    def enc(t):
        with torch.no_grad():return torch.cat([net.encode(b) for b in t.split(256)]).numpy()
    zu,ze=enc(tx[:10000]),enc(te);pca=PCA(32,random_state=SEED).fit(zu)
    store('native_masked_token_transformer32',pca.transform(zu),pca.transform(ze))
    torch.save(state,P/'models/native_masked_token_transformer.pt');joblib.dump(pca,P/'models/native_masked_token_pca.joblib')
    (P/'masked_token_diagnostics.json').write_text(json.dumps(dict(n_pretrain=30000,max_tokens=64,loss=losses,seconds=time.time()-t),indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=2):main()
