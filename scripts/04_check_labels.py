"""Goal 2b: how well do the automatic labels agree with yours?

    python scripts/04_check_labels.py

Reports overall agreement, Cohen's kappa (agreement beyond chance), agreement
on each axis separately (tells you WHICH threshold is off), and per-race.
"""
import argparse
from pathlib import Path

import _common  # noqa: F401
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from undertone.config import SEASONS, SEASON_AXES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/labels.csv")
    ap.add_argument("--hand", default="data/hand_labels.csv")
    ap.add_argument("--out-dir", default="outputs")
    a = ap.parse_args()

    df = pd.read_csv(a.labels).merge(pd.read_csv(a.hand), on="path")
    skipped = (df["hand_season"] == "skip").sum()
    df = df[df["hand_season"].isin(SEASONS)]
    if df.empty:
        raise SystemExit("No overlapping hand labels found.")

    agree = (df["season"] == df["hand_season"]).mean()
    kappa = cohen_kappa_score(df["hand_season"], df["season"])
    ut = (df["undertone"] == df["hand_season"].map(lambda s: SEASON_AXES[s][0])).mean()
    dp = (df["depth"] == df["hand_season"].map(lambda s: SEASON_AXES[s][1])).mean()
    clear = df[~df["ambiguous"]]

    print(f"Hand-labeled images: {len(df)} (skipped {skipped})")
    print(f"Season agreement:   {agree:.1%}   (chance ~25%)")
    print(f"Cohen's kappa:      {kappa:.2f}   (<0.2 poor, 0.2-0.4 fair, 0.4-0.6 moderate, >0.6 good)")
    print(f"Undertone agreement (warm/cool):  {ut:.1%}")
    print(f"Depth agreement     (light/deep): {dp:.1%}")
    if len(clear):
        print(f"Agreement on non-ambiguous faces: {(clear['season'] == clear['hand_season']).mean():.1%} (n={len(clear)})")
    print("\nAgreement by race:")
    print(df.assign(ok=df["season"] == df["hand_season"]).groupby("race")["ok"].agg(["mean", "count"]).round(2))

    cm = confusion_matrix(df["hand_season"], df["season"], labels=SEASONS)
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    out = Path(a.out_dir) / "label_vs_hand_confusion.png"
    _common.plot_confusion(cm, SEASONS, "Auto labels vs your labels", out)
    print(f"\nSaved {out}")
    print("Next: if one axis is much worse, re-run 02_make_labels.py --hand data/hand_labels.csv")


if __name__ == "__main__":
    main()
