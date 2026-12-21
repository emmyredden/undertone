"""UTKFace file handling and the PyTorch dataset."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import RACES, GENDERS, AGE_BINS, AGE_LABELS

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def parse_utk_filename(name: str) -> dict:
    """'26_1_2_20170116174525125.jpg.chip.jpg' -> age 26, Female, Asian.
    A handful of UTKFace files are missing fields; those come back as None."""
    parts = Path(name).name.split("_")
    out = {"age": None, "gender": None, "race": None}
    try:
        out["age"] = int(parts[0])
        out["gender"] = GENDERS.get(int(parts[1]))
        out["race"] = RACES.get(int(parts[2]))
    except (IndexError, ValueError):
        pass
    return out


def list_images(root) -> pd.DataFrame:
    root = Path(root)
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS)
    rows = [{"path": str(p), **parse_utk_filename(p.name)} for p in paths]
    df = pd.DataFrame(rows, columns=["path", "age", "gender", "race"])
    df["age_group"] = pd.cut(df["age"], bins=AGE_BINS, labels=AGE_LABELS, right=False)
    return df


def stratified_sample(df: pd.DataFrame, col: str, per_group: int, seed: int = 0) -> pd.DataFrame:
    """Up to `per_group` rows from each value of `col` (missing values count as a group)."""
    keys = df[col].astype(object).where(df[col].notna(), "Unknown")
    parts = [g.sample(min(len(g), per_group), random_state=seed) for _, g in df.groupby(keys)]
    return pd.concat(parts) if parts else df.head(0)


def make_splits(df: pd.DataFrame, seed: int = 42, val: float = 0.15, test: float = 0.15) -> pd.Series:
    """Stratify by season x race so every group shows up in val and test.
    Done per group by hand, so tiny groups (e.g. the few faces with no race
    recorded) can't crash it; a group of 1 just goes to train."""
    strata = df["season"].astype(str) + "|" + df["race"].fillna("Unknown").astype(str)
    rng = np.random.default_rng(seed)
    split = np.full(len(df), "train", dtype=object)
    for idx in strata.reset_index(drop=True).groupby(strata.values).indices.values():
        perm = rng.permutation(idx)
        n_te, n_va = int(round(len(perm) * test)), int(round(len(perm) * val))
        split[perm[:n_te]] = "test"
        split[perm[n_te:n_te + n_va]] = "val"
    return pd.Series(split, index=df.index)


try:
    import torch
    from torch.utils.data import Dataset
    from PIL import Image

    class FaceSeasonDataset(Dataset):
        def __init__(self, df: pd.DataFrame, classes: list[str], transform, norm: dict):
            self.paths = df["path"].tolist()
            self.y = df["season"].map({c: i for i, c in enumerate(classes)}).to_numpy()
            self.reg = np.stack([(df["L"] - norm["L_mean"]) / norm["L_std"],
                                 (df["hue"] - norm["hue_mean"]) / norm["hue_std"]], 1).astype(np.float32)
            self.transform = transform

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, i):
            img = Image.open(self.paths[i]).convert("RGB")
            return self.transform(img), int(self.y[i]), torch.from_numpy(self.reg[i])
except ImportError:  # torch only needed for training / prediction
    pass
