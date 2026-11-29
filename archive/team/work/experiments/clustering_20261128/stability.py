"""Assignment stability and cross-algorithm overlap for interpretable models."""
from pathlib import Path
import json
import numpy as np,pandas as pd,joblib
from sklearn.base import clone
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

P=Path(__file__).resolve().parent;SEED=20261128

def overlaps(a,b,k):
    c=np.zeros((k,int(np.max(b))+1),dtype='int32');np.add.at(c,(a,b),1)
    jac=c/np.maximum(c.sum(1)[:,None]+c.sum(0)[None,:]-c,1)
    best=jac.argmax(1)
    return best,jac[np.arange(k),best]

def main():
    rows=[];summ=[]
    for view in ['topic_en128_cos','topic_fr128_cos','glove50_cos']:
        run=f'{view}__kmeans_full__32';model=joblib.load(P/'models'/f'{run}.joblib')
        x=np.load(P/'views'/f'{view}.npy',mmap_mode='r');s=np.load(P/'views'/f'{view}_split.npz');fit=s['fit'];val=s['val']
        ref=np.load(P/'assignments'/f'{run}.npz')['labels'];js=[]
        for seed in [SEED+1,SEED+2]:
            m=clone(model).set_params(random_state=seed).fit(x[fit]);other=m.predict(x[val])
            ari=adjusted_rand_score(ref[val],other);best,jac=overlaps(ref[val],other,32)
            js.append(jac);summ.append(dict(view=view,seed=seed,val_ari=ari))
        avg=np.mean(js,axis=0)
        g=np.load(P/'assignments'/f'{view}__gmm_diag__32.npz')['labels']
        best,jac=overlaps(ref,g,32)
        higher=P/'assignments'/f'{view}__kmeans_full__64.npz'
        h=np.load(higher)['labels'] if higher.exists() else None
        for c in range(32):
            r=dict(view=view,cluster=c,seed_best_jaccard_val=float(avg[c]),
                gmm_match=int(best[c]),gmm_best_jaccard=float(jac[c]))
            if h is not None:
                counts=np.bincount(h[ref==c],minlength=64);order=np.argsort(counts)[::-1][:4]
                r['k64_children']=json.dumps([dict(cluster=int(j),count=int(counts[j]),share=float(counts[j]/counts.sum())) for j in order])
            rows.append(r)
    pd.DataFrame(rows).to_csv(P/'cluster_stability.csv',index=False)
    pd.DataFrame(summ).to_csv(P/'stability_summary.csv',index=False)
    print(pd.DataFrame(summ).to_string(index=False))

if __name__=='__main__':
    with threadpool_limits(limits=2):main()
