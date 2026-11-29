"""Research-only small-proxy-label readouts AFTER all clustering is fixed.

Hard k-means membership or GMM posterior probabilities -> linear ridge. Cluster
fits never open this script or labels. Reuses the previous study's exact draws.
"""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd,joblib
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

P=Path(__file__).resolve().parent;OLD=P.parent/'selfsupervised_20261128'
sys.path.insert(0,str(OLD))
from evaluate import select_labels,probe,stats,SEED

def main():
    e=pd.read_pickle(OLD/'eval_features.pkl');es=pd.read_pickle(OLD/'eval_svd.pkl')
    labels=pd.read_pickle(OLD/'labels.pkl');assert np.array_equal(labels.id,e.id)
    assert np.array_equal(e.id,es.id)
    y=labels[['V_proxy','A_proxy']].to_numpy('float64')
    bmeta=json.loads((P/'views/native_barlow32_z.json').read_text())
    native=np.load(OLD/'representations/native_svd64.npz')['e']
    fr=e.source.isin(['assemblee','senat']).to_numpy()
    ev={
        'glove50_cos':normalize(np.nan_to_num(e[[f'glove_mean_{i:02}' for i in range(50)]].to_numpy('float32'))),
        'word64_cos':normalize(es[[f'tfidf_svd_{i:02}' for i in range(64)]].to_numpy('float32')),
        'all_pca32':np.load(OLD/'representations/pca32.npz')['e'],
        'native_barlow32_z':(np.load(OLD/'representations/native_barlow32.npz')['e']-bmeta['mean'])/bmeta['sd'],
        'native_fr32_cos':normalize(native[fr,:32]),'native_en32_cos':normalize(native[~fr,32:])}
    ev={key:np.asarray(value,dtype='float32') for key,value in ev.items()}
    erows={view:np.arange(len(e)) for view in ev}
    erows['native_fr32_cos']=np.flatnonzero(fr);erows['native_en32_cos']=np.flatnonzero(~fr)
    feats={};local={};rows=[];predictions={};fits=[]
    metrics=pd.read_csv(P/'metrics.csv')
    for r in metrics.itertuples():
        if r.view not in ev or r.k not in [16,32,64]:continue
        model=joblib.load(P/'models'/f'{r.run}.joblib')
        z=ev[r.view];u=np.load(P/'views'/f'{r.view}.npy',mmap_mode='r')
        if r.algorithm.startswith('gmm'):
            ex=model.predict_proba(z).astype('float32')
            # Standardization uses unlabeled cluster probabilities, never proxy.
            mus=[];sqs=[]
            for lo in range(0,len(u),4096):
                p=model.predict_proba(u[lo:lo+4096]);mus.append(p.sum(0));sqs.append((p*p).sum(0))
            mu=np.sum(mus,axis=0)/len(u);sd=np.sqrt(np.maximum(np.sum(sqs,axis=0)/len(u)-mu*mu,1e-8))
        else:
            lab=np.load(P/'assignments'/f'{r.run}.npz')['labels'];mu=np.bincount(lab,minlength=r.k)/len(lab)
            sd=np.sqrt(mu*(1-mu)).clip(1e-4);ex=np.eye(r.k,dtype='float32')[model.predict(z)]
        ex=np.clip((ex-mu)/sd,-10,10).astype('float64')
        if r.view.startswith('native_fr') or r.view.startswith('native_en'):
            local[(r.view,r.algorithm,r.k)]=ex
        else:feats[r.run]=ex
    for algo in ['kmeans','kmeans_full','gmm_diag']:
        for k in [16,32,64]:
            a=local.get(('native_fr32_cos',algo,k));b=local.get(('native_en32_cos',algo,k))
            if a is None or b is None:continue
            z=np.zeros((len(e),2*k));z[fr,:k]=a;z[~fr,k:]=b
            feats[f'native_paired__{algo}__{k}']=z
    base=np.load(OLD/'representations/all342.npz');mu=base['u'].mean(0);sd=base['u'].std(0).clip(1e-4)
    baseline=np.clip((base['e']-mu)/sd,-10,10).astype('float64')
    for name in ['word64_cos__kmeans_full__64','native_paired__kmeans_full__64','all_pca32__gmm_diag__32']:
        feats['all342_plus__'+name]=np.column_stack([baseline,feats[name]])
    for name,x in feats.items():
        for n in [200,400]:
            for draw in range(5):
                ids=select_labels(labels,n,SEED+draw)
                raw,cal,alpha,slope=probe(x,y,ids,SEED+draw)
                for part in ['holdout5k','mock_test']:
                    m=labels.part.eq(part).to_numpy()
                    for j,axis in enumerate(['V','A']):
                        for calibration,pred in [('raw',raw),('oof_moments',cal)]:
                            rows.append(dict(method=name,n_labels=n,draw=draw,part=part,axis=axis,
                                calibration=calibration,n_eval=int(m.sum()),**stats(pred[m,j],y[m,j])))
                fits.append(dict(method=name,n_labels=n,draw=draw,alpha=alpha.tolist(),slope=slope.tolist()))
                if n==400 and draw==0:predictions[name]=cal.astype('float32')
        print(name,flush=True)
        pd.DataFrame(rows).to_csv(P/'readout_results.csv',index=False)
    d=pd.DataFrame(rows)
    d.groupby(['method','n_labels','part','axis','calibration']).agg(ccc_mean=('ccc','mean'),
        ccc_sd=('ccc','std'),pearson_mean=('pearson','mean'),rmse_mean=('rmse','mean')).reset_index().to_csv(P/'readout_summary.csv',index=False)
    np.savez_compressed(P/'readout_predictions_draw0.npz',**predictions)
    (P/'readout_fits.json').write_text(json.dumps(fits,indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=2):main()
