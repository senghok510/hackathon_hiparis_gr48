import json, pandas as pd, sys
rows = [json.loads(l) for l in open('/workspace/va/results/results.jsonl')]
d = pd.DataFrame(rows).drop_duplicates('name', keep='last')
cols = [c for c in ['name', 'protocol', 'ccc_V', 'ccc_A', 'ccc_mean', 'ccc2_V', 'ccc2_A', 'ccc2_mean'] if c in d]
d = d[cols].sort_values('ccc_mean', ascending=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500); pd.set_option('display.max_colwidth', 70)
print(d.to_string(index=False))
