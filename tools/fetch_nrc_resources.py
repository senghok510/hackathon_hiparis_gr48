"""Download the NRC-VAD lexicons from their author, for upstream rebuilds.

The lexicons are not redistributed in the handover. See the author's
terms at https://saifmohammad.com/WebPages/nrc-vad.html before using
these research data.
Final model replay/training from included features does not need this command.
"""

import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URLS = {
    'v1': (
        'https://saifmohammad.com/WebDocs/Lexicons/NRC-VAD-Lexicon.zip',
        'nrc_v1',
    ),
    'v2': (
        'https://saifmohammad.com/WebDocs/Lexicons/NRC-VAD-Lexicon-v2.1.zip',
        'nrc_v2',
    ),
}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--version', choices=['v1', 'v2', 'both'], default='both')
    ap.add_argument('--output-dir', type=Path, default=ROOT / 'resources')
    args = ap.parse_args()
    for key in list(URLS) if args.version == 'both' else [args.version]:
        url, folder = URLS[key]
        destination = (args.output_dir / folder).resolve()
        destination.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=90) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(destination):
                raise ValueError('Unsafe archive path')
        archive.extractall(destination)
        print('Downloaded', key, 'from the author to', destination)
