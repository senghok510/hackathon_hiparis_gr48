"""Fingerprint supplied CSVs or remote cached Parquet, without reading any labels."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
remote = '--remote' in sys.argv
manifest = {}
for split in ('train', 'test'):
    nh, th = hashlib.sha256(), hashlib.sha256()
    count = 0
    if remote:
        import pyarrow.parquet as pq
        f = pd.read_parquet(f'/workspace/hick/ssl/{split}_feats.parquet')
        t = pd.read_parquet(f'/workspace/hick/ssl/{split}_text.parquet')
        assert np.array_equal(f.id, t.id)
        f['clean_text'] = t.clean_text
        cols = json.loads((BASE/'data_probe.json').read_text())[0].keys()
        f = f[list(cols)]
        chunks = (f.iloc[i:i+50000] for i in range(0, len(f), 50000))
    else:
        chunks = pd.read_csv(BASE.parent.parent/f'x_{split}_final.csv', chunksize=50000)
    for d in chunks:
        nums = [c for c in d if c not in ('id','clean_text','source','date')]
        x = np.nan_to_num(d[nums].to_numpy(dtype='<f4'), nan=0., posinf=0., neginf=0.)
        nh.update(d.id.to_numpy(dtype='<i8').tobytes())
        nh.update(x.tobytes())
        th.update(d[['id','clean_text','date','source']].to_csv(index=False,lineterminator='\n').encode())
        count += len(d)
    manifest[split] = dict(rows=count, columns=nums, numeric_sha256=nh.hexdigest(), text_metadata_sha256=th.hexdigest())
    print(split, count, nh.hexdigest(), th.hexdigest(), flush=True)
(BASE/('remote_manifest.json' if remote else 'source_manifest.json')).write_text(json.dumps(manifest, indent=2))
