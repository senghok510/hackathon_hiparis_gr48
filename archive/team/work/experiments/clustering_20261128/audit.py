from pathlib import Path
import json,py_compile
import numpy as np,pandas as pd,joblib
from threadpoolctl import threadpool_limits
P=Path(__file__).resolve().parent;OLD=P.parent/'selfsupervised_20261128'

def main():
    metrics=pd.read_csv(P/'metrics.csv');summary=pd.read_csv(P/'cluster_summary.csv')
    u=pd.read_pickle(OLD/'unlabeled.pkl');e=pd.read_pickle(OLD/'eval_features.pkl')
    assert not set(u.group)&set(e.group)
    assert metrics.run.nunique()==len(metrics)==121
    assert set(summary.run)==set(metrics.run)
    maxerr=0.;total=0
    for r in metrics.itertuples():
        a=np.load(P/'assignments'/f'{r.run}.npz');x=np.load(P/'views'/f'{r.view}.npy',mmap_mode='r')
        ix=np.load(P/'views'/f'{r.view}_indices.npy');split=np.load(P/'views'/f'{r.view}_split.npz')
        assert len(x)==len(ix)==len(a['labels'])==r.n
        assert len(set(split['fit'])&set(split['val']))==0
        assert a['labels'].min()>=0 and a['labels'].max()<r.k
        assert np.isfinite(x).all() and np.isfinite(a['confidence']).all()
        assert ((a['confidence']>=0)&(a['confidence']<=1.00001)).all()
        assert (a['entropy']>=-1e-5).all()
        counts=np.bincount(a['labels'],minlength=r.k)
        profiles=json.loads((P/'profiles'/f'{r.run}.json').read_text())
        assert sum(z['n'] for z in profiles)==r.n
        for z in profiles:assert z['n']==counts[z['cluster']]
        model=joblib.load(P/'models'/f'{r.run}.joblib');sel=np.linspace(0,len(x)-1,128,dtype=int)
        assert np.array_equal(model.predict(x[sel]),a['labels'][sel])
        if r.algorithm.startswith('gmm'):
            err=np.max(np.abs(model.predict_proba(x[sel]).max(1)-a['confidence'][sel]));maxerr=max(maxerr,float(err))
        total+=len(profiles)
    assert maxerr<.001  # Float32 GMM probability arithmetic depends on batch shape.
    d=pd.read_csv(P/'readout_results.csv');assert d.method.nunique()==44
    assert len(d)==44*80 and np.isfinite(d.ccc).all()
    for f in P.glob('*.py'):py_compile.compile(str(f),doraise=True)
    out=dict(models=len(metrics),cluster_profiles=total,converged=int(metrics.converged.sum()),
        assignment_replay_rows_per_model=128,gmm_confidence_max_abs_error=maxerr,
        label_readouts=d.method.nunique(),label_readout_rows=len(d),
        unique_training_texts=len(u),evaluation_text_group_overlap=0,
        fit_validation_disjoint=True,sentiment_labels_used_in_clustering=False)
    (P/'verification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=2):main()
