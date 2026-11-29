"""Prototype/PCA controls using supplied features and native-language SVD only."""
from pathlib import Path
import numpy as np,joblib
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
from train_representations import store,SEED
P=Path(__file__).resolve().parent

def main():
    a=np.load(P/'representations/raw214_plus_native_svd64.npz');x=a['u'];e=a['e']
    mu=x.mean(0);sd=np.maximum(x.std(0),1e-4);x=np.clip((x-mu)/sd,-8,8);e=np.clip((e-mu)/sd,-8,8)
    for method,model in [('native_kmeans32',MiniBatchKMeans(32,batch_size=4096,n_init=3,random_state=SEED)),
                          ('native_pca32',PCA(32,random_state=SEED))]:
        model.fit(x);store(method,model.transform(x),model.transform(e))
        joblib.dump(dict(model=model,mean=mu,sd=sd),P/'models'/f'{method}.joblib')

if __name__=='__main__':
    with threadpool_limits(limits=2):main()
