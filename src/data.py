"""Load Banking77 and make reproducible train / validation / test splits.

Source: PolyAI's own public GitHub release of Banking77 (CSV files), so this
works without a Hugging Face account or access to huggingface.co:
https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data

Banking77 ships with train (10,003) and test (3,080). We carve a stratified
10% validation split out of train. Validation is used for early stopping,
temperature scaling and threshold selection; test is touched only once,
for the final numbers.

Label ids follow the alphabetical order of the 77 intent names, which is the
same order the Hugging Face copy (PolyAI/banking77) uses.
"""
from __future__ import annotations

import argparse
import io
import json
import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = Path("data")
SEED = 42
BASE_URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/"


def _fetch(name: str, raw_dir: Path) -> Path:
    """Download one file from PolyAI's GitHub once and keep a local copy."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / name
    if not path.exists():
        with urllib.request.urlopen(BASE_URL + name, timeout=60) as r:
            path.write_bytes(r.read())
    return path


def label_names(data_dir: Path = DATA_DIR) -> list[str]:
    cats = json.loads(_fetch("categories.json", data_dir / "raw").read_text())
    return sorted(cats)


def _clean(df: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    to_id = {n: i for i, n in enumerate(names)}
    unknown = set(df["category"]) - set(to_id)
    if unknown:
        raise ValueError(f"Unknown intent names in CSV: {sorted(unknown)[:5]}")
    df = df.assign(text=df["text"].astype(str).str.strip(), label=df["category"].map(to_id))
    return df[["text", "label"]]


def load_splits(data_dir: Path = DATA_DIR) -> dict[str, pd.DataFrame]:
    """Return {'train', 'val', 'test'} DataFrames with columns text, label."""
    if (data_dir / "train.csv").exists():
        return {s: pd.read_csv(data_dir / f"{s}.csv") for s in ("train", "val", "test")}

    names = label_names(data_dir)
    train_full = _clean(pd.read_csv(_fetch("train.csv", data_dir / "raw")), names)
    test = _clean(pd.read_csv(_fetch("test.csv", data_dir / "raw")), names)
    train, val = train_test_split(
        train_full, test_size=0.10, stratify=train_full["label"], random_state=SEED
    )
    splits = {"train": train, "val": val, "test": test}
    for name, df in splits.items():
        df.reset_index(drop=True).to_csv(data_dir / f"{name}.csv", index=False)
    return {k: v.reset_index(drop=True) for k, v in splits.items()}


HINGLISH_DIR = Path("hinglish")


def load_hinglish(data_dir: Path = HINGLISH_DIR) -> dict[str, pd.DataFrame]:
    """Hand-written romanized Hindi-English messages for the same 77 intents.

    hinglish/train.tsv (about 12 per intent) is split into train and a 2-per-intent
    validation set; hinglish/test.tsv (3 per intent) was written separately, and any
    training message too close to a test message was removed, so test stays held out.
    """
    names = label_names()
    train_full = _clean(pd.read_csv(data_dir / "train.tsv", sep="\t"), names)
    test = _clean(pd.read_csv(data_dir / "test.tsv", sep="\t"), names)
    train, val = train_test_split(train_full, test_size=2 * len(names), stratify=train_full["label"],
                                  random_state=SEED)
    return {"train": train.reset_index(drop=True), "val": val.reset_index(drop=True),
            "test": test.reset_index(drop=True)}


def load_splits_with_hinglish() -> dict[str, pd.DataFrame]:
    """Banking77 train/val plus Hinglish train/val. Test stays English Banking77 (Hinglish test is separate)."""
    en, hi = load_splits(), load_hinglish()
    return {"train": pd.concat([en["train"], hi["train"]], ignore_index=True),
            "val": pd.concat([en["val"], hi["val"]], ignore_index=True),
            "test": en["test"]}


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    splits = load_splits()
    for name, df in splits.items():
        counts = df["label"].value_counts()
        print(f"{name:5s} n={len(df):5d} classes={counts.size} min/class={counts.min()} max/class={counts.max()}")
    overlap = set(splits["train"]["text"]) & set(splits["test"]["text"])
    print(f"exact duplicate texts shared by train and test: {len(overlap)}")
