"""Goal 1a: measure skin color for every image.

    python scripts/01_extract_skin.py --data-dir data/UTKFace --out data/measurements.csv
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import _common  # noqa: F401
import pandas as pd

from undertone.data import list_images
from undertone.skin import load_rgb, measure_skin


def _measure(path, white_balance):
    try:
        return {"path": path, **measure_skin(load_rgb(path), white_balance=white_balance)}
    except Exception as e:
        return {"path": path, "error": str(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/UTKFace")
    ap.add_argument("--out", default="data/measurements.csv")
    ap.add_argument("--white-balance", action="store_true", help="gray-world correct before measuring")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="only first N images (quick test)")
    a = ap.parse_args()

    files = list_images(a.data_dir)
    if a.limit:
        files = files.head(a.limit)
    print(f"Measuring {len(files)} images ...")
    fn = partial(_measure, white_balance=a.white_balance)
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(fn, files["path"], chunksize=64))

    df = files.merge(pd.DataFrame(rows), on="path")
    if "error" in df:
        bad = df["error"].notna()
        print(f"Skipped {bad.sum()} unreadable images")
        df = df[~bad].drop(columns="error")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)

    print(f"Saved {len(df)} rows to {a.out}")
    print(f"Faces where skin mask failed (used whole region): {df['used_fallback'].mean():.1%}")
    print("\nMedian L* / hue angle by race:")
    print(df.groupby("race")[["L", "hue", "chroma"]].median().round(1))


if __name__ == "__main__":
    main()
