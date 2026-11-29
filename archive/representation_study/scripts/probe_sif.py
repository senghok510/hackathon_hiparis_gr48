"""Probes on token-derived features: SIF / plain GloVe-300 means, lexicon-induced VAD stats."""
import sys; sys.path.insert(0, '/workspace/va/scripts')
from common import *
fe = load_feats(); ids = fe.id.values
ALL = fe.drop(columns=['id']).values.astype(np.float32)
lf = pd.read_parquet(f'{ROOT}/feat/lexind_feats.parquet'); assert (lf.id.values == ids).all()
LX = lf.drop(columns=['id']).values.astype(np.float32)
for nm in ['sif50_a0.001', 'sif50_a0.0001', 'sif300_a0.001', 'sif300_a0.0001', 'mean300']:
    S = np.load(f'{ROOT}/feat/{nm}.npy').astype(np.float32)
    probe_manual(S, ids, f'ridge-manual {nm}'); probe_proxy(S, ids, f'ridge {nm}')
    probe_manual(np.hstack([ALL, S]), ids, f'ridge-manual ALL + {nm}')
probe_manual(LX, ids, 'ridge-manual lexicon-induced feats (18)'); probe_proxy(LX, ids, 'ridge lexicon-induced feats (18)')
probe_manual(np.hstack([ALL, LX]), ids, 'ridge-manual ALL + lexicon-induced feats')
S = np.load(f'{ROOT}/feat/sif300_a0.001.npy').astype(np.float32)
probe_manual(np.hstack([ALL, LX, S]), ids, 'ridge-manual ALL + lexind + sif300')
