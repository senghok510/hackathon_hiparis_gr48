"""Reevaluate frozen study outputs using supplied target-population moments.

No representation is retrained. Previously saved 400-label outputs are reused
exactly; missing 200-label outputs are reproduced by the original readout code.
Target values are used only for scoring, never for output moment calibration.
"""
from pathlib import Path
import hashlib
import json
import sys
import time
import zipfile

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
BASE = OUT.parent
ROOT = BASE.parents[1]
sys.path.insert(0, str(BASE))
from evaluate import SEED, probe, select_labels, stats

TARGET = ROOT / 'validation/y_test_1pct_mock_rescaled.csv'
DESIRED_MEAN = np.array([.485, .518], dtype=np.float64)
DESIRED_SD = np.array([.081, .079], dtype=np.float64)
AXES = ['V', 'A']
TARGET_COLUMNS = ['valence_chunks_weighted_mean', 'arousal_chunks_weighted_mean']


def match_moments(p):
    """Affine match, and bounded monotone match where clipping is necessary.

The bounded solution adjusts both location and positive scale until the final
clipped vector, rather than the vector before clipping, has the desired moments.
Population standard deviations (ddof=0) are used throughout.
    """
    p = np.asarray(p, dtype=np.float64)
    assert np.isfinite(p).all() and np.all(p.std(0) > 1e-12)
    z = (p-p.mean(0))/p.std(0)
    affine = DESIRED_MEAN + z*DESIRED_SD
    bounded = affine.copy()
    meta = []
    for j, axis in enumerate(AXES):
        a, b = float(DESIRED_MEAN[j]), float(DESIRED_SD[j])
        outside = (affine[:, j] < 0) | (affine[:, j] > 1)
        if outside.any():
            def residual(theta):
                q = np.clip(theta[0] + np.exp(theta[1])*z[:, j], 0, 1)
                return np.array([q.mean()-DESIRED_MEAN[j],
                                 q.std()-DESIRED_SD[j]])/DESIRED_SD[j]
            fit = least_squares(residual, [a, np.log(b)],
                                ftol=1e-13, xtol=1e-13, gtol=1e-13,
                                max_nfev=1000)
            assert fit.success and np.max(np.abs(residual(fit.x))) < 1e-10
            a, b = float(fit.x[0]), float(np.exp(fit.x[1]))
            bounded[:, j] = np.clip(a+b*z[:, j], 0, 1)
        meta.append(dict(axis=axis, original_mean=float(p[:, j].mean()),
                         original_sd=float(p[:, j].std()),
                         center_before_clip=a, scale_before_clip=b,
                         affine_outside=int(outside.sum()),
                         bounded_endpoints=int(np.isin(bounded[:, j], [0., 1.]).sum()),
                         final_mean=float(bounded[:, j].mean()),
                         final_sd=float(bounded[:, j].std())))
    np.testing.assert_allclose(bounded.mean(0), DESIRED_MEAN, rtol=0, atol=1e-11)
    np.testing.assert_allclose(bounded.std(0), DESIRED_SD, rtol=0, atol=1e-11)
    assert bounded.min() >= 0 and bounded.max() <= 1
    return affine, bounded, meta


def representations():
    reps = {f.stem: f for f in sorted((BASE/'representations').glob('*.npz'))
            if zipfile.is_zipfile(f)}
    for name, f in list(reps.items()):
        if name in ['dae32', 'group_dae32', 'family_transformer32',
                    'native_token_cnn32', 'native_token_transformer32',
                    'native_masked_token_transformer32', 'barlow32',
                    'semantic_to_nrc_mlp_latent32']:
            reps['raw214_plus_'+name] = (BASE/'representations/raw214.npz', f)
        if name == 'barlow32':
            reps['all342_plus_barlow32'] = (BASE/'representations/all342.npz', f)
    return reps


def normalize_rep(f):
    if isinstance(f, tuple):
        z = [np.load(ff) for ff in f]
        n = min(len(a['u']) for a in z)
        u = np.column_stack([a['u'][:n] for a in z])
        x = np.column_stack([a['e'] for a in z])
    else:
        z = np.load(f)
        u, x = z['u'], z['e']
    mu, sd = u.mean(0), np.maximum(u.std(0), 1e-4)
    return np.clip((x-mu)/sd, -10, 10).astype('float64')


def main():
    start = time.time()
    labels = pd.read_pickle(BASE/'labels.pkl')
    target = pd.read_csv(TARGET)
    assert target.id.is_unique and labels.id.is_unique
    mask = labels.part.eq('mock_test').to_numpy()
    test = labels.loc[mask].copy()
    test = test.merge(target, on='id', how='left', validate='one_to_one', sort=False)
    assert len(test) == mask.sum() and test[TARGET_COLUMNS].notna().all().all()
    assert np.array_equal(test.id, labels.loc[mask, 'id'])
    assert not set(test.group) & set(labels.loc[labels.part.eq('pool10k'), 'group'])
    test[['id', 'source', 'group', *TARGET_COLUMNS]].to_csv(OUT/'evaluation_rows.csv', index=False)
    y_old = labels.loc[mask, ['V_proxy', 'A_proxy']].to_numpy(dtype=np.float64)
    y_new = test[TARGET_COLUMNS].to_numpy(dtype=np.float64)
    y_train = labels[['V_proxy', 'A_proxy']].to_numpy(dtype=np.float64)
    sources = {'all': np.ones(len(test), dtype=bool),
               **{s: test.source.eq(s).to_numpy() for s in sorted(test.source.unique())}}
    rows, calibration, fits, reproduction = [], [], [], []
    original_metrics = pd.read_csv(BASE/'probe_results.csv')
    original_metrics = original_metrics.loc[
        original_metrics.part.eq('mock_test') & original_metrics.calibration.eq('oof_moments')]
    original_metrics = original_metrics.set_index(['method', 'n_labels', 'draw', 'axis'])

    def evaluate(method, family, n_labels, draw, p):
        affine, bounded, meta = match_moments(p)
        common = dict(method=method, family=family, n_labels=n_labels, draw=draw)
        calibration.extend([{**common, **item} for item in meta])
        for comparison, pred, truth in [
            ('original', p, y_old),
            ('targets_only', p, y_new),
            ('affine', affine, y_new),
            ('bounded', bounded, y_new),
        ]:
            for source, take in sources.items():
                for j, axis in enumerate(AXES):
                    pp, yy = pred[take, j], truth[take, j]
                    metric = stats(pp, yy)
                    denominator = pp.var()+yy.var()+(pp.mean()-yy.mean())**2
                    cb = float(2*pp.std()*yy.std()/denominator)
                    assert abs(metric['ccc']-metric['pearson']*cb) < 1e-11
                    rows.append(dict(**common, comparison=comparison, source=source,
                                     axis=axis, n_eval=int(take.sum()), **metric,
                                     moment_factor=cb, target_mean=float(yy.mean()),
                                     target_sd=float(yy.std())))
        if family == 'probe':
            for j, axis in enumerate(AXES):
                old_ccc = original_metrics.loc[(method, n_labels, draw, axis), 'ccc']
                from evaluate import ccc
                err = abs(ccc(p[:, j], y_old[:, j])-old_ccc)
                assert err < 2e-7, (method, n_labels, draw, axis, err)
                reproduction.append(dict(**common, axis=axis, original_ccc_abs_error=err))
        return affine, bounded

    # Reproduce 200-label readouts only: the original study saved 400-label outputs.
    cache_path = OUT/'original_predictions_200.npz'
    if cache_path.exists():
        z = np.load(cache_path)
        original_200 = {k: z[k] for k in z.files}
    else:
        original_200 = {}
        for name, f in representations().items():
            x = normalize_rep(f)
            assert len(x) == len(labels)
            for draw in range(5):
                ids = select_labels(labels, 200, SEED+draw)
                assert len(set(labels.loc[ids, 'group'])) == 200
                raw, cal, alpha, slope = probe(x, y_train, ids, SEED+draw)
                original_200[f'{name}__{draw}'] = cal[mask].astype(np.float64)
                fits.append(dict(method=name, n_labels=200, draw=draw,
                                 alpha=alpha.tolist(), calibration_slope=slope.tolist()))
            print('reproduced', name, 'elapsed_s', round(time.time()-start), flush=True)
        np.savez_compressed(cache_path, **original_200)
        (OUT/'reproduced_200_fits.json').write_text(json.dumps(fits, indent=2))

    for n in [200, 400]:
        if n == 400:
            z = np.load(BASE/'probe_predictions_400.npz')
            original = {k: z[k][mask].astype(np.float64) for k in z.files}
        else:
            original = original_200
        bounded_saved, affine_saved = {}, {}
        assert len(original) == 67*5
        for key, p in original.items():
            name, draw = key.rsplit('__', 1)
            a, b = evaluate(name, 'probe', n, int(draw), p)
            bounded_saved[key], affine_saved[key] = b, a
        np.savez_compressed(OUT/f'predictions_{n}_bounded.npz', **bounded_saved)
        np.savez_compressed(OUT/f'predictions_{n}_affine.npz', **affine_saved)
        print('evaluated all probes', n, 'elapsed_s', round(time.time()-start), flush=True)

    z = np.load(BASE/'direct_predictions.npz')
    bounded_saved, affine_saved = {}, {}
    assert len(z.files) == 23
    for name in z.files:
        a, b = evaluate(name, 'direct', 0, 0, z[name][mask].astype(np.float64))
        bounded_saved[name], affine_saved[name] = b, a
    np.savez_compressed(OUT/'predictions_direct_bounded.npz', **bounded_saved)
    np.savez_compressed(OUT/'predictions_direct_affine.npz', **affine_saved)

    results = pd.DataFrame(rows)
    results.to_csv(OUT/'results.csv', index=False)
    group = ['method', 'family', 'n_labels', 'comparison', 'source', 'axis']
    results.groupby(group).agg(
        ccc_mean=('ccc', 'mean'), ccc_sd=('ccc', 'std'),
        pearson_mean=('pearson', 'mean'), spearman_mean=('spearman', 'mean'),
        rmse_mean=('rmse', 'mean'), moment_factor_mean=('moment_factor', 'mean'),
        pred_mean=('pred_mean', 'mean'), pred_sd=('pred_sd', 'mean'),
        n_eval=('n_eval', 'first'), n_draws=('draw', 'nunique'),
    ).reset_index().to_csv(OUT/'summary.csv', index=False)
    pd.DataFrame(calibration).to_csv(OUT/'moment_calibration.csv', index=False)
    pd.DataFrame(reproduction).to_csv(OUT/'reproduction_checks.csv', index=False)
    excluded = target.loc[~target.id.isin(test.id), ['id']]
    excluded.to_csv(OUT/'excluded_ids.csv', index=False)
    moments = []
    for name, frame in [('full_target_file', target), ('evaluated_subset', test)]:
        for j, axis in enumerate(AXES):
            yy = frame[TARGET_COLUMNS[j]].to_numpy(dtype=np.float64)
            moments.append(dict(population=name, axis=axis, n=len(yy),
                                mean=float(yy.mean()), sd=float(yy.std()),
                                desired_mean=float(DESIRED_MEAN[j]),
                                desired_sd=float(DESIRED_SD[j])))
    pd.DataFrame(moments).to_csv(OUT/'target_moments.csv', index=False)
    manifest = dict(
        target_file=str(TARGET), target_sha256=hashlib.sha256(TARGET.read_bytes()).hexdigest(),
        mean=DESIRED_MEAN.tolist(), sd=DESIRED_SD.tolist(), sd_ddof=0,
        n_target_file=len(target), n_evaluated=len(test), n_excluded=len(excluded),
        n_probe_methods=67, n_direct_methods=23, label_budgets=[200, 400], draws=5,
        calibration_population='entire 3611-row mock evaluation subset, independently per model/draw/axis',
        calibration_target_values_used=False,
        readout_training_labels='unchanged original proxy pool10k labels; research use only',
        n_metric_rows=len(rows), elapsed_seconds=time.time()-start,
        original_ccc_max_abs_error=max(r['original_ccc_abs_error'] for r in reproduction),
    )
    (OUT/'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=3):
        main()
