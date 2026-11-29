"""Generate portable copies of historical token scripts, with path-only changes."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
dest = ROOT/'src/token_model'
dest.mkdir(parents=True, exist_ok=True)
source = ROOT/'archive/team/work/ssl/box'

train = (source/'train_tok.py').read_text()
train = train.replace("import os, sys, time, math, argparse,", "from pathlib import Path\nPACKAGE = Path(__file__).resolve().parents[2]\nimport os, sys, time, math, argparse,")
train = train.replace("default='/workspace/hick/tok'", "default=str(PACKAGE/'outputs/token_data')")
train = train.replace("else '/workspace/hick/tok/eval_ids.parquet'", "else str(PACKAGE/'data/training/token_eval_ids.parquet')")
(dest/'train_tok.py').write_text(train)

extract = (source/'extract_tok.py').read_text()
extract = extract.replace('import sys, argparse,', 'from pathlib import Path\nPACKAGE = Path(__file__).resolve().parents[2]\nimport sys, argparse,')
extract = extract.replace("ap.add_argument('--tag'", "ap.add_argument('--data-dir', default=str(PACKAGE/'outputs/token_data')); ap.add_argument('--tag'")
extract = extract.replace("a.ckpt or [p for p in glob.glob(f'/workspace/hick/tok*/ckpt_{a.tag}.pt')][0]", "a.ckpt or str(PACKAGE/'models/token/ckpt_base.pt')")
extract = extract.replace("map_location='cpu')", "map_location='cpu', weights_only=False)")
extract = extract.replace("+ (['--device', a.device] if a.device else [])", "+ ['--dir', a.data_dir] + (['--device', a.device] if a.device else [])")
(dest/'extract_tok.py').write_text(extract)
print('Generated portable token train/extract scripts; training mathematics unchanged.')
