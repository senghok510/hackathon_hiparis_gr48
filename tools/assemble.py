"""Build the handover from the authorized local workspace; no external uploads.

This builder is the only script that knows the original workspace layout.
The src entry points use package-relative paths and run after relocation.
"""
from pathlib import Path
import gzip
import hashlib
import json
import shutil
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PKG = Path(__file__).resolve().parents[1]
SRC = PKG.parent
WORK = SRC/'Hickathon/work'
records = []


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(2**20), b''):
            h.update(b)
    return h.hexdigest()


def copy(source, dest):
    target = PKG/dest
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        shutil.copy2(source, target)
    digest = sha(source)
    if sha(target) != digest:
        raise ValueError(f'Copy mismatch: {source}')
    records.append(dict(source=str(source.relative_to(SRC)), package=str(target.relative_to(PKG)), bytes=target.stat().st_size, sha256=digest))


def copy_tree(source, dest, suffixes=None):
    for p in sorted(source.rglob('*')):
        if p.is_file() and '__pycache__' not in p.parts and (suffixes is None or p.suffix in suffixes):
            copy(p, Path(dest)/p.relative_to(source))


def main():
    for name in ['docs', 'configs', 'data/raw', 'data/training', 'data/evaluation', 'data/frozen', 'data/features', 'models', 'predictions', 'results', 'verification']:
        (PKG/name).mkdir(parents=True, exist_ok=True)
    # Original code is preserved, not rewritten and presented as the historical run.
    for p in sorted(WORK.glob('*.py')):
        copy(p, Path('archive/team/work')/p.name)
    for p in ['RESULTS.md', 'TWO_FEATURE_APPROACH.md']:
        copy(WORK/p, Path('archive/team/work')/p)
    copy_tree(WORK/'ssl', 'archive/team/work/ssl', {'.py', '.md', '.txt', '.sh'})
    copy_tree(WORK/'translation_tfidf_pipeline', 'archive/team/work/translation_tfidf_pipeline')
    copy_tree(WORK/'validation/scripts', 'archive/team/work/validation/scripts', {'.py'})
    # Preserve exploratory code/results without duplicating multi-GB latent matrices.
    for e in ['selfsupervised_20261128', 'clustering_20261128']:
        copy_tree(WORK/'experiments'/e, Path('archive/team/work/experiments')/e, {'.py', '.md', '.json', '.csv', '.txt', '.png'})
    copy_tree(SRC/'Hickathon Work/ssl_va_experiments', 'archive/representation_study', {'.py', '.md', '.json', '.txt'})
    copy_tree(SRC/'Hickathon Work Codex/experiments/democracy_ssl_20261129', 'archive/codex_study', {'.py', '.md', '.json', '.txt'})
    copy_tree(SRC/'Hickathon Ashot Work/notebooks', 'archive/ashot/notebooks')
    copy_tree(SRC/'Hickathon Ashot Work/résultats', 'archive/ashot/results')
    copy(SRC/'Hickathon Ashot Work/README_HICKATHON_02_14_EN.md', 'archive/ashot/HANDOVER_ORIGINAL.md')
    copy_tree(WORK/'analysis/ashot_integration_20261129', 'archive/integration', {'.py', '.md', '.csv', '.json', '.png', '.txt', '.log'})
    copy(WORK/'submissions/leaderboard_scores.csv', 'results/leaderboard_scores.csv')
    for n in ['pred_test_v3_manual_blend.csv', 'pred_test_v3_candidate.csv']:
        copy(WORK/'out'/n, Path('predictions')/n)
    for n in ['ashot_01_experts_identity.csv', 'ashot_02_experts_tanh_A.csv']:
        copy(WORK/'submissions/ashot_20261129'/n, Path('predictions')/n)
    for p in sorted((SRC/'Hickathon Work').glob('y_test_1pct_*mock*.csv')):
        copy(p, Path('data/evaluation')/p.name)
    copy(WORK/'manual_V_A_annotation.csv', 'data/training/manual_V_A_annotation.csv')
    copy(SRC/'Hickathon/Hi!ckathon-Challenge/y_test_zero.csv', 'data/y_test_zero.csv')
    copy(SRC/'Hickathon/Hi!ckathon-Challenge/Features_dictionary_EN_FR.xlsx', 'docs/Features_dictionary_EN_FR.xlsx')
    for n in ['Feature families.md', 'GLOVE_procedure.md', 'NRC_VAD_procedure.md']:
        copy(SRC/'Hickathon'/n, Path('docs/original_explainers')/n)
    for n in ['glove_features.py', 'nrc_vad_features.py']:
        copy(SRC/'Hickathon'/n, Path('archive/feature_reconstruction')/n)
    copy(WORK/'cache/translation/text_en_french_rows.parquet', 'data/features/text_en_french_rows.parquet')
    copy_tree(WORK/'cache/tfidf_svd/models', 'models/translated_tfidf_svd')
    copy_tree(WORK/'cache/v2', 'models/team_v2')
    for n in ['induced_lexicon.pkl', 'word_freq.pkl']:
        copy(WORK/'cache'/n, Path('models/team_v2')/n)
    for n in ['full_base.parquet', 'tokfeat_base_all_tm16.parquet']:
        copy(WORK/'ssl/data'/n, Path('data/features')/n)
    copy(WORK/'ssl/data/full_manual_components.parquet', 'data/frozen/full_manual_components.parquet')
    for n in ['vocab.txt', 'lex.npz']:
        copy(WORK/'ssl/data/tok'/n, Path('models/token')/n)
    for base, files in [('nrc_v1/NRC-VAD-Lexicon', ['README.txt']),
                        ('nrc_v2/NRC-VAD-Lexicon-v2.1', ['README.txt'])]:
        for n in files:
            copy(WORK/'ext'/base/n, Path('resources')/base/n)
    print('Copied archived sources and final-method artifacts', flush=True)

    full_cols = pq.ParquetFile(WORK/'ssl/data/full_base.parquet').schema_arrow.names
    base = [c for c in full_cols if c not in ('id', 'source')]
    token = [c for c in pq.ParquetFile(WORK/'ssl/data/tokfeat_base_all_tm16.parquet').schema_arrow.names if c != 'id']
    assert len(base) == 372 and len(token) == 264
    labtok = pd.concat([pd.read_parquet(WORK/'ssl/data/tokfeat_base.parquet', columns=['id']+token),
                        pd.read_parquet(WORK/'ssl/data/manual/tokfeat_base_manual.parquet', columns=['id']+token)]).drop_duplicates('id').set_index('id')
    pool = pd.read_parquet(WORK/'ssl/data/eval_rows.parquet')
    pool = pool[pool.part == 'pool'].reset_index(drop=True)
    manual = pd.read_parquet(WORK/'ssl/data/manual_rows.parquet').reset_index(drop=True)
    def mat(frame):
        t = labtok.loc[frame.id, token].to_numpy(np.float64, copy=True)
        mask = np.array([c.startswith('tm_') for c in token])
        t[:, mask] = t[:, mask].astype(np.float16).astype(np.float64)
        return np.column_stack([frame[base].to_numpy(np.float64), t])
    np.savez_compressed(PKG/'data/training/manual_head_inputs.npz',
                        pool_ids=pool.id.to_numpy(), pool_features=mat(pool),
                        manual_ids=manual.id.to_numpy(), manual_features=mat(manual),
                        manual_labels=manual[['V', 'A']].to_numpy(float))
    (PKG/'configs/manual_feature_columns.json').write_text(json.dumps(dict(baseline=base, token=token), indent=2))
    numeric = pd.read_csv(SRC/'Hickathon/Hi!ckathon-Challenge/x_train_final.csv', nrows=0).columns.tolist()
    families = {
        'A': numeric[4:33], 'B': [c for c in numeric if c.startswith('nrc_')],
        'D': [c for c in numeric if c.startswith('glove_mean_')],
        'E': [f'tfidf_svd_{j:02d}' for j in range(64)],
        'F': [c for c in numeric if c.startswith('native_')],
        'G': [c for c in numeric if c.startswith('en_')],
        'H': [c for c in numeric if c.startswith('ctx_')],
        'I': [f'char_tfidf_svd_{j:02d}' for j in range(64)],
    }
    assert {k: len(v) for k, v in families.items()} == dict(A=29, B=32, D=50, E=64, F=37, G=38, H=28, I=64)
    assert not set(families['A']) & {'id', 'date', 'source', 'clean_text'}
    (PKG/'configs/feature_families.json').write_text(json.dumps(families, indent=2))
    anchors = json.loads((SRC/'Hickathon Ashot Work/résultats/02_multiview/config.json').read_text())['anchors']
    (PKG/'configs/ashot_anchors.json').write_text(json.dumps(anchors, indent=2))
    (PKG/'configs/final_methods.json').write_text(json.dumps(dict(
        targets=['valence_chunks_weighted_mean', 'arousal_chunks_weighted_mean'],
        moments=dict(V=dict(mean=.485, sd=.081), A=dict(mean=.518, sd=.079)),
        manual_head=dict(features=636, annotation_rows=622, ridge_weights=dict(V=.2, A=.7), lightgbm_weights=dict(V=.8, A=.3),
                         label_provenance='Human annotations according to the team'),
        ashot=dict(V_experts='ABDEFGHI', A_experts='ADEFGHI', V_transform='midrank_normal', A_transform='midrank_uniforme', output_shape='identity'),
        results=dict(manual_leaderboard_V=.63, manual_leaderboard_A=.59, ashot_identity_leaderboard_A=.69, ashot_tanh_leaderboard_A=.66)), indent=2))
    # This compact metadata is sufficient to audit source balance and exact-text overlap.
    manual[['id', 'source', 'clean_text', 'V', 'A']].to_csv(PKG/'data/training/annotation_rows.csv', index=False)
    mock = pd.read_csv(SRC/'Hickathon Ashot Work/résultats/02_multiview/evaluation_groups.csv')
    mock.to_csv(PKG/'data/evaluation/evaluation_groups.csv', index=False)
    print('Exported 636-dimensional head-training inputs without pool proxy labels', flush=True)
    print('Column A preview:', families['A'][:4], flush=True)

    # Keep raw inputs self-contained while avoiding an extra uncompressed 2.7 GB copy.
    for n in ['x_train_final.csv', 'x_test_final.csv']:
        source = SRC/'Hickathon/Hi!ckathon-Challenge'/n
        dest = PKG/'data/raw'/(n+'.gz')
        if not dest.exists():
            with source.open('rb') as inp, dest.open('wb') as out:
                with gzip.GzipFile(filename=n, mode='wb', fileobj=out, compresslevel=3, mtime=0) as gz:
                    shutil.copyfileobj(inp, gz, length=2**20)
        records.append(dict(source=str(source.relative_to(SRC)), package=str(dest.relative_to(PKG)),
                            source_uncompressed_sha256=sha(source), sha256=sha(dest), bytes=dest.stat().st_size))
        print('Included', n, f'{dest.stat().st_size/2**20:.1f} MiB compressed', flush=True)
    (PKG/'verification/source_copy_manifest.json').write_text(json.dumps(records, indent=2))
    print('Assembly complete', PKG, flush=True)


if __name__ == '__main__':
    main()
