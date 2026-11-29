"""Fetch standalone NRC-VAD lexicons directly from their author for upstream rebuilding.

The lexicons are not redistributed in this repository. Review the author's
terms at https://saifmohammad.com/WebPages/nrc-vad.html before using them.
Final model replay and inference from packaged features do not require running
this script.
"""

from __future__ import annotations

import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URLS = {
    "v1": (
        "https://saifmohammad.com/WebDocs/Lexicons/NRC-VAD-Lexicon.zip",
        "nrc_v1",
    ),
    "v2": (
        "https://saifmohammad.com/WebDocs/Lexicons/NRC-VAD-Lexicon-v2.1.zip",
        "nrc_v2",
    ),
}


def main() -> None:
    """CLI entry point for downloading NRC-VAD lexicon archives."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version", choices=["v1", "v2", "both"], default="both"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "resources"
    )
    args = parser.parse_args()

    keys = list(URLS) if args.version == "both" else [args.version]
    for key in keys:
        url, folder = URLS[key]
        destination = (args.output_dir / folder).resolve()
        destination.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=90) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(destination):
                raise ValueError(f"Unsafe archive path: {member.filename}")
        archive.extractall(destination)
        print("Downloaded", key, "from the author to", destination)


if __name__ == "__main__":
    main()
