"""Export existing v2 predictions, without fitting any sentiment labels."""
from pathlib import Path
import sys
import pandas as pd,numpy as np
P=Path(__file__).resolve().parent
ROOT=P.parents[2]
sys.path.insert(0,str(ROOT/'work'))
import v2

def main():
    e=pd.read_parquet(P/'eval_features.parquet')
    cache=pd.concat([pd.read_parquet(ROOT/'work/cache/train_feats.parquet'),
                     pd.read_parquet(ROOT/'work/cache/test_feats.parquet')]).drop_duplicates('id').set_index('id')
    more=[c for c in cache if c.startswith(('lx_','r_'))]
    e=e.merge(cache[more],left_on='id',right_index=True,how='left',validate='one_to_one')
    from lexfeat import rule_features
    # r_verdict is newer than the train cache.
    rules=rule_features(e)
    for c in rules: e[c]=rules[c].values
    A=v2.load();d=v2.add_indicators(e,A);s=v2.Scorer(A)
    score=s.raw_scores(d);pred=s.predict(d)
    np.savez_compressed(P/'existing_baseline.npz',scores=np.column_stack([score['V'],score['A']]),
                        predictions=np.column_stack([pred['V'],pred['A']]),ids=e.id.values)
    # Portable native lexicon/rule baseline inputs, without any target column.
    d[['id']+more].to_pickle(P/'native_extra_features.pkl')
    print('existing v2 baseline',len(e),flush=True)

if __name__=='__main__':main()
