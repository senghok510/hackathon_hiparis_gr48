"""Shared paths, constants and small loaders used by every entry point.

All paths are resolved from this file's location, so the scripts work no
matter which directory they are launched from.
"""
import json
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Project layout
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data'
RAW_DIR = DATA_DIR / 'raw'
CONFIG_DIR = ROOT / 'configs'
MODEL_DIR = ROOT / 'models'
OUTPUT_DIR = ROOT / 'outputs'
PREDICTION_DIR = ROOT / 'predictions'

SUBMISSION_TEMPLATE = DATA_DIR / 'y_test_zero.csv'
ASHOT_MODEL = (ROOT / 'archive' / 'ashot' / 'results' / '08_full_test'
               / 'models_08.joblib')

# ---------------------------------------------------------------------------
# Targets and calibration
# ---------------------------------------------------------------------------
TARGET_COLUMNS = [
    'valence_chunks_weighted_mean',
    'arousal_chunks_weighted_mean',
]
TARGETS = 'VA'

# Working (mean, standard deviation) of each target, rows in TARGETS order.
MOMENTS = np.array([[0.485, 0.081],
                    [0.518, 0.079]])

# Number of rows in the full TRAIN partition (used for sampling fractions).
TRAIN_ROWS = 869_896

# Sources whose original text is French (translated to English elsewhere).
FRENCH_SOURCES = ['assemblee', 'senat']

# Feature families computed from text by our own TF-IDF + SVD, not supplied
# as precomputed columns in the raw CSVs.
TEXT_FAMILIES = 'EI'


def raw_csv(split):
    """Return the path of the raw CSV for ``split`` ('train' or 'test').

    Both the plain ``.csv`` and the gzip-compressed ``.csv.gz`` file names
    are accepted, the plain file being preferred when both exist.

    Raises:
        FileNotFoundError: if neither file is present in ``data/raw``.
    """
    for suffix in ('.csv', '.csv.gz'):
        path = RAW_DIR / f'x_{split}_final{suffix}'
        if path.exists():
            return path
    raise FileNotFoundError(
        f'Raw {split} data not found. Put x_{split}_final.csv (or .csv.gz) '
        f'in {RAW_DIR}.')


def load_json(name):
    """Load ``configs/<name>.json`` and return the parsed object."""
    return json.loads((CONFIG_DIR / f'{name}.json').read_text())


def precomputed_families(families):
    """Return the feature families that are read directly from raw columns.

    Args:
        families: mapping ``family letter -> list of column names``.
    """
    return {key: cols for key, cols in families.items()
            if key not in TEXT_FAMILIES}
