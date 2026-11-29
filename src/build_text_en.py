"""Assemble the English text view from raw CSVs and saved French-to-English translations.

English-origin rows precede French-origin rows, matching the historical builder.
No translation model, labels, or network calls are required.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from metrics import ROOT

FRENCH_SOURCES = ("assemblee", "senat")


def assemble() -> pd.DataFrame:
    """Merge raw train/test rows with saved translations for French parliaments."""
    frames = []
    for split in ("train", "test"):
        raw_path = ROOT / "data" / "raw" / f"x_{split}_final.csv.gz"
        if not raw_path.exists():
            raise FileNotFoundError(
                f"Raw input file not found: {raw_path}. "
                "Place x_train_final.csv.gz and x_test_final.csv.gz under data/raw/."
            )
        frame = pd.read_csv(raw_path, usecols=["id", "source", "clean_text"])
        frame["split"] = split
        frames.append(frame)

    combined = pd.concat(frames, ignore_index=True)
    combined["clean_text"] = combined["clean_text"].fillna("")
    is_french = combined["source"].isin(FRENCH_SOURCES)

    english = combined.loc[~is_french].rename(columns={"clean_text": "text_en"})
    translations = pd.read_parquet(
        ROOT / "data" / "features" / "text_en_french_rows.parquet",
        columns=["id", "text_en"],
    )
    if not translations["id"].is_unique:
        raise ValueError("Duplicate IDs found in text_en_french_rows.parquet")

    french = combined.loc[is_french, ["id", "split", "source"]].merge(
        translations, how="left", on="id", validate="one_to_one"
    )
    if not french["text_en"].notna().all():
        raise ValueError("Missing English translations for one or more French rows")

    return pd.concat(
        [english[["id", "split", "source", "text_en"]], french],
        ignore_index=True,
    )


def main() -> None:
    """CLI entry point for assembling text_en_all.parquet."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "text_en_all.parquet",
        help="Destination Parquet path.",
    )
    args = parser.parse_args()

    result = assemble()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(args.output, index=False, compression="zstd")
    print(result.shape, result.groupby(["split", "source"]).size().to_dict())


if __name__ == "__main__":
    main()
