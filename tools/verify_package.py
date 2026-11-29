"""Validate the packaged final artifacts; no network access.

Checks, in order:
    1. every file in ``predictions/`` matches the submission template and
       is finite and within [0, 1]; their CCC scores are written to
       ``results/final_method_ccc.csv``;
    2. CCC is recomputed independently and agrees with ``metrics.py``;
    3. annotation rows and mock rows share no IDs or exact texts;
    4. the packaged manual-head fit has the historical weights/alphas;
    5. the reproduced full-TEST outputs (``outputs/``) match the archived
       submissions;
    6. the replay script also works after copying it to another folder;
    7. every relative link in the README and docs resolves.

The report is written to ``verification/package_checks.json``.

Usage:
    python tools/verify_package.py
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from metrics import COLS, DEFAULT_LABELS, evaluate  # noqa: E402

TEMPLATE_ROWS = 372812
REPRODUCTION_TOLERANCE = 5e-7
REPLAY_DEPENDENCIES = [
    'data/y_test_zero.csv',
    'data/frozen/full_manual_components.parquet',
    'archive/ashot/results/08_full_test/full_raw.csv',
    'predictions/pred_test_v3_manual_blend.csv',
    'predictions/ashot_01_experts_identity.csv',
]


def normalise_text(text):
    """Lower-case and collapse whitespace, to compare texts exactly."""
    return re.sub(r'\s+', ' ', str(text).casefold()).strip()


def check_predictions(result):
    """Validate every archived prediction file and save its CCC scores."""
    template = pd.read_csv(ROOT / 'data' / 'y_test_zero.csv')
    assert len(template) == TEMPLATE_ROWS and template.id.is_unique
    evaluations = []
    for path in sorted((ROOT / 'predictions').glob('*.csv')):
        frame = pd.read_csv(path)
        assert list(frame) == list(template)
        assert frame.id.equals(template.id)
        values = frame[COLS].to_numpy(float)
        assert np.isfinite(values).all()
        assert ((values >= 0) & (values <= 1)).all()
        scores = evaluate(path, DEFAULT_LABELS)
        for scope in ['mock_moment_matched', 'full_test_moment_matched']:
            for target in 'VA':
                evaluations.append(dict(file=path.name, target=target,
                                        scope=scope,
                                        ccc=scores[scope][target]))
        result[path.name] = dict(
            rows=len(frame), schema=True, template_ids=True,
            finite_bounded=True, mean=values.mean(0).tolist(),
            population_sd=values.std(0).tolist())
    pd.DataFrame(evaluations).to_csv(
        ROOT / 'results' / 'final_method_ccc.csv', index=False)

    identity = pd.read_csv(ROOT / 'predictions'
                           / 'ashot_01_experts_identity.csv')
    tanh = pd.read_csv(ROOT / 'predictions' / 'ashot_02_experts_tanh_A.csv')
    assert identity[COLS[0]].equals(tanh[COLS[0]])


def check_ccc_formula():
    """Recompute CCC as 1 - MSE / denominator and compare with metrics."""
    labels = pd.read_csv(DEFAULT_LABELS)
    y_true = labels[COLS].to_numpy()
    for filename in ['pred_test_v3_manual_blend.csv',
                     'ashot_01_experts_identity.csv']:
        path = ROOT / 'predictions' / filename
        pred = (pd.read_csv(path).set_index('id')
                .loc[labels.id, COLS].to_numpy())
        pred = (np.array([0.485, 0.518]) + np.array([0.081, 0.079])
                * (pred - pred.mean(0)) / pred.std(0))
        denominator = (y_true.var(0) + pred.var(0)
                       + (y_true.mean(0) - pred.mean(0)) ** 2)
        value = 1 - np.mean((y_true - pred) ** 2, axis=0) / denominator
        expected = evaluate(path, DEFAULT_LABELS)['mock_moment_matched']
        difference = value - np.array([expected['V'], expected['A']])
        assert np.max(np.abs(difference)) < 1e-12


def check_separation(result):
    """Check that annotation and mock rows share no IDs or exact texts."""
    labels = pd.read_csv(DEFAULT_LABELS)
    manual = pd.read_csv(ROOT / 'data' / 'training'
                         / 'annotation_rows.csv')
    groups = pd.read_csv(ROOT / 'data' / 'evaluation'
                         / 'evaluation_groups.csv')
    manual_groups = manual.clean_text.map(normalise_text)
    assert not set(manual.id) & set(labels.id)
    assert not set(manual_groups) & set(groups.text_group)

    annotations = (pd.read_csv(ROOT / 'data' / 'training'
                               / 'manual_V_A_annotation.csv')
                   .set_index('id').loc[manual.id])
    assert np.array_equal(manual[['V', 'A']].to_numpy(),
                          annotations[['valence', 'arousal']].to_numpy())
    result['separation'] = dict(
        annotation_rows=len(manual),
        annotation_text_groups=manual_groups.nunique(),
        mock_rows=len(labels), mock_text_groups=groups.text_group.nunique(),
        id_overlap=0, exact_text_overlap=0)


def check_manual_fit(result):
    """Check the packaged manual-head weights and Ridge alphas."""
    fitted = json.loads(
        (ROOT / 'models' / 'manual_head' / 'fit.json').read_text())
    assert abs(fitted['V']['ridge_weight'] - 0.2) < 1e-12
    assert abs(fitted['A']['ridge_weight'] - 0.7) < 1e-12
    assert np.isclose(fitted['V']['ridge_alpha'], 562.341325190349)
    assert fitted['A']['ridge_alpha'] == 1000
    result['recovered_training_selection'] = fitted


def check_reproductions(result):
    """Compare reproduced full-TEST outputs with archived submissions."""
    pairs = [
        ('reproduced_manual_from_features.csv',
         'pred_test_v3_manual_blend.csv'),
        ('reproduced_ashot_identity.csv', 'ashot_01_experts_identity.csv'),
    ]
    for name, archived in pairs:
        reproduced = pd.read_csv(ROOT / 'outputs' / name)
        reference = pd.read_csv(ROOT / 'predictions' / archived)
        assert reproduced.id.equals(reference.id)
        error = np.max(np.abs(reproduced[COLS].to_numpy()
                              - reference[COLS].to_numpy()), axis=0)
        assert (error < REPRODUCTION_TOLERANCE).all(), (name, error)
        result[name] = dict(
            maximum_absolute_difference=dict(
                zip('VA', error.tolist(), strict=True)),
            all_test_rows=True)


def check_relocated_replay(result):
    """Run the replay from a copied package in an unrelated directory.

    Data files are hard-linked (read-only) and PYTHONPATH is cleared, so
    the run proves that scripts do not depend on the original location.
    """
    with tempfile.TemporaryDirectory(prefix='hiparis-portability-',
                                     dir=ROOT / 'verification') as temp:
        package = Path(temp) / 'moved_package'
        shutil.copytree(ROOT / 'src', package / 'src',
                        ignore=shutil.ignore_patterns('__pycache__'))
        for relative in REPLAY_DEPENDENCIES:
            target = package / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(ROOT / relative, target)
        env = os.environ.copy()
        env.pop('PYTHONPATH', None)
        process = subprocess.run(
            [sys.executable, str(package / 'src' / 'replay_predictions.py')],
            cwd=temp, env=env, text=True, capture_output=True, timeout=120)
        if process.returncode:
            raise RuntimeError(process.stderr)
        result['relocated_replay'] = json.loads(process.stdout)


def check_document_links(result):
    """Check that every relative Markdown link in the docs resolves."""
    missing = []
    for page in [ROOT / 'README.md', *(ROOT / 'docs').glob('*.md')]:
        for link in re.findall(r'\]\(([^)]+)\)', page.read_text()):
            link = link.strip('<>')
            if '://' in link or link.startswith('#'):
                continue
            target = page.parent / urllib.parse.unquote(link.split('#')[0])
            if not target.exists():
                missing.append(dict(file=str(page.relative_to(ROOT)),
                                    link=link))
    assert not missing, missing
    result['authored_document_links'] = 'all resolve'


def main():
    """Run every check and write the JSON report."""
    result = {}
    check_predictions(result)
    check_ccc_formula()
    check_separation(result)
    check_manual_fit(result)
    check_reproductions(result)
    check_relocated_replay(result)
    check_document_links(result)
    result['upstream_token_checkpoint'] = (
        'not included; final feature exports and final head reproduction '
        'are included')
    report = ROOT / 'verification' / 'package_checks.json'
    report.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
