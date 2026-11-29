"""Category 1: pretext tasks. Hide a feature group, predict it from other (non-leaking) groups with a GPU MLP.
Pretext model is trained on rows whose text is NOT in the manual / eval sets, so all probed rows are out-of-sample.
Outputs per task: predictions (all rows) + 128-d bottleneck latent (all rows) -> feat/pt_<task>.npz"""
import sys; sys.path.insert(0, '/workspace/va/scripts')
from common import *
import torch, torch.nn as nn, hashlib
t0 = time.time()
fe = load_feats(); meta = load_meta(); fam = families(fe.columns)
ids = fe.id.values
tx = pd.read_parquet(f'{ROOT}/feat/text.parquet', columns=['id', 'text_en'])
assert (tx.id.values == ids).all()
probe_texts = set(tx.text_en[tx.id.isin(set(manual().id) | set(eval_set().id))])
excl_rows = tx.text_en.isin(probe_texts).values
h = pd.util.hash_pandas_object(tx.text_en, index=False).values
val_rows = (h % 50 == 0) & ~excl_rows & ~tx.text_en.duplicated().values
trn_rows = ~excl_rows & ~(h % 50 == 0) & ~tx.text_en.duplicated().values   # v2: dedup texts (stops memorising repeated short exclamations)
print('pretext train rows', trn_rows.sum(), 'val', val_rows.sum(), 'excluded', excl_rows.sum(), flush=True)
sif = np.load(f'{ROOT}/feat/sif300_a0.001.npy').astype(np.float32)
fr = meta.source.isin(['assemblee', 'senat']).values

PUNCT_A = [c for c in fam['A'] if any(k in c for k in ['question', 'exclamation', 'ellipsis', 'period', 'comma', 'semicolon', 'colon', 'dash', 'quotation', 'parenthesis', 'repeated_punct', 'interruption'])]
PUNCT_ANY = set(PUNCT_A) | {c for c in fe.columns if any(k in c for k in ['question', 'exclamation', 'punctuation', 'bracket', 'quote', 'parenth', 'ellipsis'])}
def cols(*fs, drop=()):
    out = []
    for f in fs: out += [c for c in fam[f] if c not in drop]
    return out

def mat(cs): return fe[cs].values.astype(np.float32)

SUFFIX = '_v2'
TASKS = {
  # denoised lexicon sentiment: semantics -> lexicon statistics
  'nrc_from_sem': dict(X=lambda: np.hstack([mat(cols('D', 'E')), sif]), Y=cols('B', 'H', drop=PUNCT_ANY) + [c for c in fam['G'] if c not in PUNCT_ANY], rows=None),
  # exclamatory content (French rows carry '!' 25% of the time); inputs carry no punctuation info
  'excl_from_content_fr': dict(X=lambda: np.hstack([mat(cols('D', 'E', 'B') + cols('H', drop=PUNCT_ANY)), sif]),
                               Y=['exclamation_present', 'exclamation_density', 'native_end_exclamation', 'native_exclamation_sentence_fraction', 'native_exclamation_first_quarter', 'native_exclamation_last_quarter'], rows=fr),
  'excl_from_content_all': dict(X=lambda: np.hstack([mat(cols('D', 'E', 'B') + cols('H', drop=PUNCT_ANY)), sif]),
                               Y=['exclamation_present', 'exclamation_density', 'native_end_exclamation', 'native_exclamation_sentence_fraction'], rows=None),
  'ques_from_content': dict(X=lambda: np.hstack([mat(cols('D', 'E', 'B') + cols('H', drop=PUNCT_ANY)), sif]),
                            Y=['question_present', 'question_density', 'native_end_question', 'native_question_sentence_fraction', 'native_question_first_quarter'], rows=None),
  # all punctuation / prosody stats from content
  'punct_from_content': dict(X=lambda: np.hstack([mat(cols('D', 'E', 'B') + cols('H', drop=PUNCT_ANY)), sif]),
                             Y=sorted(PUNCT_ANY & set(fe.columns) - {'id'}), rows=None),
  # cross-family: semantics -> every non-semantic family
  'cross_from_sem': dict(X=lambda: np.hstack([mat(cols('D', 'E')), sif]), Y=cols('A', 'B', 'F', 'G', 'H'), rows=None),
  # cross-family: GloVe mean only -> NRC stats (the user's example)
  'nrc_from_glove': dict(X=lambda: mat(cols('D')), Y=cols('B'), rows=None),
}

class Net(nn.Module):
    def __init__(s, d_in, d_out, lat=128):
        super().__init__()
        s.enc = nn.Sequential(nn.Linear(d_in, 1024), nn.GELU(), nn.Dropout(0.1), nn.Linear(1024, 512), nn.GELU(), nn.Dropout(0.1), nn.Linear(512, lat))
        s.head = nn.Sequential(nn.GELU(), nn.Linear(lat, 256), nn.GELU(), nn.Linear(256, d_out))
    def forward(s, x): z = s.enc(x); return s.head(z), z

def run(name, epochs=8, bs=4096):
    T = TASKS[name]
    X = T['X'](); Ycols = [c for c in T['Y'] if c in fe.columns]
    Y = fe[Ycols].values.astype(np.float32)
    rows = T['rows'] if T['rows'] is not None else np.ones(len(X), bool)
    tr = trn_rows & rows; va = val_rows & rows
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; X = (X - mu) / sd
    ym, ys = Y[tr].mean(0), Y[tr].std(0) + 1e-6; Yn = (Y - ym) / ys
    dev = 'cuda'
    LOW = torch.cuda.mem_get_info()[0] < 6e9   # shared GPU: stream batches from pinned CPU memory when short on memory
    Xg = torch.tensor(X, device='cpu' if LOW else dev); Yg = torch.tensor(Yn, device='cpu' if LOW else dev)
    if LOW: Xg = Xg.pin_memory(); Yg = Yg.pin_memory()
    G_ = (lambda T, j: T[j.cpu()].to(dev, non_blocking=True)) if LOW else (lambda T, j: T[j])
    tri = torch.tensor(np.where(tr)[0], device=dev); vai = torch.tensor(np.where(va)[0], device=dev)
    net = Net(X.shape[1], Y.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    steps = epochs * (len(tri) // bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    k = 0; best = (-9, None, None)
    for ep in range(epochs):
        net.train(); perm = tri[torch.randperm(len(tri), device=dev)]
        for b in range(0, len(perm) - bs + 1, bs):
            j = perm[b:b + bs]; p, _ = net(G_(Xg, j)); loss = ((p - G_(Yg, j)) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); k += 1
        net.eval()
        with torch.no_grad():
            pv = torch.cat([net(G_(Xg, vai[i:i + 65536]))[0] for i in range(0, len(vai), 65536)]).cpu().numpy()
        yv = Yn[va]
        r = np.array([np.corrcoef(pv[:, j], yv[:, j])[0, 1] if yv[:, j].std() > 0 else np.nan for j in range(Y.shape[1])])
        print(f'  {name} ep{ep} loss {loss.item():.4f} val mean r {np.nanmean(r):.3f}', flush=True)
        if np.nanmean(r) > best[0]: best = (np.nanmean(r), {kk: v.detach().clone() for kk, v in net.state_dict().items()}, r)
    net.load_state_dict(best[1]); r = best[2]; net.eval()
    with torch.no_grad():
        P, Z = [], []
        for i in range(0, len(Xg), 65536):
            p, z = net(Xg[i:i + 65536].to(dev)); P.append(p.cpu().numpy()); Z.append(z.cpu().numpy())
    P = np.concatenate(P) * ys + ym; Z = np.concatenate(Z)
    rr = dict(zip(Ycols, np.round(r, 3)))
    sub = subset_rows()
    np.savez(f'{ROOT}/feat/pt_{name}{SUFFIX}.npz', P=P[sub].astype(np.float32), Z=Z[sub].astype(np.float16), ids=ids[sub], cols=np.array(Ycols), val_r=r)
    print(f'{name}: {len(Ycols)} targets, val r per target: {rr}  ({time.time() - t0:.0f}s)', flush=True)
    return P, Z, Ycols

if __name__ == '__main__':
    names = sys.argv[1:] or list(TASKS)
    for n in names: run(n)
