"""Compare all strategies on the proxy validation set, including label-free ensembles and calibration."""
import sys, os
sys.path.insert(0, '/home/nucrow/W/HiParis/Hickathon/work'); sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from evalkit import score, spearman, SP, to_prior, PRIOR
from composites import composite, robust_z, first_pc, VAL_SIGNS, ARO_SIGNS

v = pd.read_parquet(f'{SP}/val/val.parquet')
parts = [v, pd.read_parquet(f'{SP}/val/val_lex.parquet'), pd.read_parquet(f'{SP}/val/val_g50.parquet')]
for p in ('val_student', 'val_w2v'):
    if os.path.exists(f'{SP}/val/{p}.parquet'):
        parts.append(pd.read_parquet(f'{SP}/val/{p}.parquet'))
D = pd.concat(parts, axis=1)
cV, ZV = composite(D, VAL_SIGNS); cA, ZA = composite(D, ARO_SIGNS)
D['U1_V'] = np.where(D.r_proc_short > 0, 0.0, cV); D['U1_A'] = cA
pV, _ = first_pc(ZV, 'nrc_V_mean'); pA, _ = first_pc(ZA, 'nrc_A_mean')

C = {}  # name -> (V, A)
C['S1  given NRC word means'] = (D.nrc_V_mean, D.nrc_A_mean)
C['S1b native NRC v2 lexicon (SIF, negation)'] = (D.lx_v_neg.fillna(0), D.lx_a_polar.fillna(0))
C['S2  GloVe50 projection'] = (D.g50_V, D.g50_A)
if 'w2v_V' in D:
    C['S2b in-domain word2vec lexicon'] = (D.w2v_V.fillna(0), D.w2v_A.fillna(0))
C['S5  first principal component'] = (pV, pA)
C['U1  unit-weighted composite + rules'] = (D.U1_V, D.U1_A)
if 'stu_V' in D:
    C['S3  TF-IDF student on U1 pseudo-labels'] = (D.stu_V, D.stu_A)
    C['S6  "!"-predictor (distant supervision)'] = (None, D.s6_excl)
    zV = [robust_z(D.U1_V), robust_z(D.stu_V)]; zA = [robust_z(D.U1_A), robust_z(D.stu_A), robust_z(D.s6_excl)]
    if 'w2v_V' in D:
        zV.append(robust_z(D.w2v_V.fillna(D.w2v_V.median()))); zA.append(robust_z(D.w2v_A.fillna(D.w2v_A.median())))
    eV = np.mean(zV, axis=0); eV = np.where(D.r_proc_short > 0, 0.0, eV)
    C['E1  label-free ensemble (U1 + students)'] = (eV, np.mean(zA, axis=0))

rows = [score(v, a, b, n, by_source=True) for n, (a, b) in C.items()]
R = pd.concat(rows)
pd.set_option('display.width', 250)
print(R[['name', 'target', 'spearman', 'pearson', 'rho_assemblee', 'rho_senat', 'rho_uk_commons', 'rho_us_congress']].round(3).to_string(index=False))

# calibration study on the best label-free predictor
best = 'E1  label-free ensemble (U1 + students)' if 'stu_V' in D else 'U1  unit-weighted composite + rules'
print('\nCalibration of', best)
for k, pred in zip(('V', 'A'), C[best]):
    y_proxy, y_pri = D[f'{k}_proxy'].values, D[f'{k}_prior'].values
    for shrink in (1.0, 0.8, 0.6, 0.4):
        p_pri = to_prior(pred, k, shrink)
        # same ranks mapped onto the proxy-label distribution itself (oracle-shape), shrunk to its mean
        q = (pd.Series(pred).rank().values - 0.5) / len(pred); p_proxy = np.quantile(y_proxy, q); p_proxy = y_proxy.mean() + shrink * (p_proxy - y_proxy.mean())
        print(f'  {k} shrink={shrink}: RMSE vs EmoBank-shaped labels {np.sqrt(np.mean((p_pri-y_pri)**2)):.4f} (const {np.sqrt(np.mean((PRIOR[k].mean()-y_pri)**2)):.4f}) | '
              f'RMSE vs raw proxy labels, proxy-shaped preds {np.sqrt(np.mean((p_proxy-y_proxy)**2)):.4f} (const {y_proxy.std():.4f}) | '
              f'mismatch: EmoBank-shaped preds vs raw proxy {np.sqrt(np.mean((p_pri-y_proxy)**2)):.4f}')
D[['id']].assign(E1_V=C[best][0], E1_A=C[best][1]).to_parquet(f'{SP}/val/val_best.parquet')
