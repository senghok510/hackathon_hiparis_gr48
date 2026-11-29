"""Additional native-text and redundancy-reduction controls; no target labels."""
from pathlib import Path
import numpy as np,pandas as pd,joblib,time,json,os
import torch
from torch import nn
from threadpoolctl import threadpool_limits
from train_representations import AE,scale,store,read_frame,SEED,DEVICE

P=Path(__file__).resolve().parent

def main():
    t=time.time(); root=P.parents[2]
    u=read_frame('unlabeled.parquet');e=read_frame('eval_features.parquet')
    native=joblib.load(root/'work/cache/v2/native_tfidf.joblib')
    out=[];dim=native['fr'][1].n_components
    for frame in [u,e]:
        z=np.zeros((len(frame),2*dim),dtype='float32')
        for j,lg in enumerate(['fr','en']):
            mask=frame.source.isin(['assemblee','senat']).values
            if lg=='en':mask=~mask
            vec,svd,_,_=native[lg]
            for inds in np.array_split(np.flatnonzero(mask),20):
                z[inds,j*dim:(j+1)*dim]=svd.transform(vec.transform(frame.clean_text.iloc[inds].values))
        out.append(z)
    store('native_svd64',*out)
    raw=np.load(P/'representations/raw214.npz');allx=np.load(P/'representations/all342.npz')
    store('raw214_plus_native_svd64',np.column_stack([raw['u'],out[0]]),np.column_stack([raw['e'],out[1]]))
    km=np.load(P/'representations/kmeans_distance32.npz')
    width=np.median(km['u']**2,axis=0)
    store('kmeans_rbf32',np.exp(-km['u']**2/width),np.exp(-km['e']**2/width))
    store('all342_plus_kmeans32',np.column_stack([allx['u'],km['u']]),np.column_stack([allx['e'],km['e']]))
    # Barlow-style two-view objective. This is a direct small tabular adaptation,
    # not the paper's vision training recipe or an external pretrained model.
    x=allx['u'];ev=allx['e'];torch.manual_seed(SEED)
    net=AE(x.shape[1],32).to(DEVICE);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    tx=torch.tensor(x,device=DEVICE);te=torch.tensor(ev,device=DEVICE)
    n=min(80000,len(x));tr=np.random.default_rng(SEED).permutation(len(x))[:n]
    losses=[]
    for ep in range(15):
        net.train();ls=[]
        for ids in np.array_split(np.random.permutation(tr),max(1,n//1024)):
            b=tx[ids]
            zs=[]
            for _ in range(2):
                v=b.masked_fill(torch.rand_like(b)<.3,0)+torch.randn_like(b)*.05
                z=net.encode(v);zs.append((z-z.mean(0))/(z.std(0,unbiased=False)+1e-4))
            c=zs[0].T@zs[1]/len(b);diag=torch.diagonal(c)
            loss=(diag-1).square().sum()+.01*(c-torch.diag(diag)).square().sum()
            opt.zero_grad();loss.backward();opt.step();ls.append(loss.item())
        losses.append(float(np.mean(ls)));print('barlow32',ep,losses[-1],flush=True)
    net.eval()
    def enc(t):
        with torch.no_grad():return torch.cat([net.encode(b).cpu() for b in t.split(2048)]).numpy()
    store('barlow32',enc(tx),enc(te));torch.save(net.state_dict(),P/'models/barlow32.pt')
    (P/'extra_diagnostics.json').write_text(json.dumps(dict(seconds=time.time()-t,barlow_loss=losses,n_pretrain=n),indent=2))

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):main()
