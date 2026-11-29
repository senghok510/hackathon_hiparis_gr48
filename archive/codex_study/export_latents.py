"""Recreate full-corpus tabular latents from saved encoders, without labels."""
import argparse
import numpy as np
import torch
from torch import nn
from common import P,save_array
ap=argparse.ArgumentParser();ap.add_argument('name');ap.add_argument('--output');args=ap.parse_args()
torch.set_num_threads(4);device='cuda' if torch.cuda.is_available() else 'cpu'
c=torch.load(P/'models'/f'{args.name}.pt',map_location='cpu',weights_only=False)
x=np.load(P/'features.npy',mmap_mode='r');idx=c.get('input_indices');k=c.get('latent',32);vae=c.get('vae',False)
enc=nn.Sequential(nn.Linear(len(idx) if idx is not None else x.shape[1],256),nn.GELU(),nn.Linear(256,k*(2 if vae else 1)))
enc.load_state_dict({key.removeprefix('encoder.'):v for key,v in c['state'].items() if key.startswith('encoder.')});enc=enc.to(device).eval();out=[]
with torch.no_grad():
    for start in range(0,len(x),16384):
        a=np.array(x[start:start+16384]);a=a[:,idx] if idx is not None else a
        h=enc(torch.tensor(a,device=device));out.append((h.chunk(2,-1)[0] if vae else h).cpu().numpy())
out=np.concatenate(out);target=P/args.output if args.output else P/'representations'/f'{args.name}.npy';target.parent.mkdir(exist_ok=True,parents=True);save_array(target,out)
print(args.name,out.shape,target,flush=True)
