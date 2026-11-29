"""Repeat the redundancy-reduction control without translated TF-IDF features."""
from pathlib import Path
import json,time
import numpy as np,torch,joblib
from threadpoolctl import threadpool_limits
from train_representations import AE,SEED,store
P=Path(__file__).resolve().parent

def main():
    t=time.time();torch.set_num_threads(2);torch.manual_seed(SEED)
    a=np.load(P/'representations/raw214_plus_native_svd64.npz');x=a['u'];e=a['e']
    mu=x.mean(0);sd=np.maximum(x.std(0),1e-4);x=np.clip((x-mu)/sd,-8,8);e=np.clip((e-mu)/sd,-8,8)
    net=AE(x.shape[1],32);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    tx=torch.tensor(x);te=torch.tensor(e);rng=np.random.default_rng(SEED);tr=rng.permutation(len(x))[:80000];losses=[]
    for ep in range(15):
        net.train();ls=[]
        for ids in np.array_split(rng.permutation(tr),len(tr)//1024):
            b=tx[ids];zs=[]
            for _ in range(2):
                v=b.masked_fill(torch.rand_like(b)<.3,0)+torch.randn_like(b)*.05
                z=net.encode(v);zs.append((z-z.mean(0))/(z.std(0,unbiased=False)+1e-4))
            c=zs[0].T@zs[1]/len(b);d=torch.diagonal(c)
            loss=(d-1).square().sum()+.01*(c-torch.diag(d)).square().sum()
            opt.zero_grad();loss.backward();opt.step();ls.append(loss.item())
        losses.append(float(np.mean(ls)));print('native_barlow',ep,losses[-1],flush=True)
    net.eval()
    def enc(t):
        with torch.no_grad():return torch.cat([net.encode(b) for b in t.split(2048)]).numpy()
    zu,ze=enc(tx),enc(te);store('native_barlow32',zu,ze)
    raw=np.load(P/'representations/raw214.npz')
    store('raw214_plus_native_barlow32',np.column_stack([raw['u'],zu]),np.column_stack([raw['e'],ze]))
    torch.save(net.state_dict(),P/'models/native_barlow32.pt');joblib.dump(dict(mean=mu,sd=sd),P/'models/native_barlow_scaler.joblib')
    (P/'native_barlow_diagnostics.json').write_text(json.dumps(dict(seconds=time.time()-t,loss=losses,n_pretrain=80000),indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=2):main()
