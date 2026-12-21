"""Goal 1b: turn measurements into season labels.

First pass (median thresholds):
    python scripts/02_make_labels.py
After hand labeling (thresholds fitted to your judgement):
    python scripts/02_make_labels.py --hand data/hand_labels.csv
"""
import argparse
import json
from pathlib import Path

import _common  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from undertone.config import SEASONS
from undertone.labels import assign_seasons, find_unusable, fit_thresholds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--measurements", default="data/measurements.csv")
    ap.add_argument("--out", default="data/labels.csv")
    ap.add_argument("--meta", default="data/label_meta.json")
    ap.add_argument("--hand", default=None, help="hand_labels.csv to fit thresholds")
    ap.add_argument("--L-thresh", type=float, default=None)
    ap.add_argument("--hue-thresh", type=float, default=None)
    ap.add_argument("--margin", type=float, default=0.15,
                    help="faces closer than this (robust z) to a boundary are flagged ambiguous")
    ap.add_argument("--min-chroma", type=float, default=5.0,
                    help="skin chroma below this = black-and-white/washed-out photo, excluded")
    ap.add_argument("--min-hue", type=float, default=0.0)
    ap.add_argument("--max-hue", type=float, default=100.0)
    ap.add_argument("--white-balance", action="store_true",
                    help="pass this if you ran 01_extract_skin.py with --white-balance")
    ap.add_argument("--plot", default="outputs/label_space.png")
    a = ap.parse_args()

    m = pd.read_csv(a.measurements)
    reason = find_unusable(m, a.min_chroma, (a.min_hue, a.max_hue))
    bad = reason != ""
    excl_path = Path(a.out).with_name("excluded.csv")
    m[bad].assign(reason=reason[bad]).to_csv(excl_path, index=False)
    print(f"Excluded {bad.sum()} of {len(m)} faces ({bad.mean():.1%}) -> {excl_path}")
    for r, n in reason[bad].value_counts().items():
        print(f"  {r}: {n}")
    m = m[~bad].reset_index(drop=True)

    L_t, h_t, fit = a.L_thresh, a.hue_thresh, None
    if a.hand:
        fit = fit_thresholds(m, pd.read_csv(a.hand))
        L_t, h_t = fit["L_thresh"], fit["hue_thresh"]
        print(f"Fitted on {fit['n']} hand labels: L*>={L_t:.1f} is light "
              f"({fit['depth_agreement']:.0%} agree), hue>={h_t:.1f} is warm "
              f"({fit['undertone_agreement']:.0%} agree)")

    df, meta = assign_seasons(m, L_t, h_t, a.margin)
    meta["white_balance"] = a.white_balance
    meta["fitted_from_hand"] = fit
    df.to_csv(a.out, index=False)
    Path(a.meta).write_text(json.dumps(meta, indent=2))

    print(f"\nThresholds: L*={meta['L_thresh']:.2f}, hue={meta['hue_thresh']:.2f}")
    print(f"Ambiguous (near a boundary): {df['ambiguous'].mean():.1%}")
    print("\nSeason counts:")
    print(df["season"].value_counts().reindex(SEASONS))
    print("\nSeason share by race (watch for groups that land almost entirely in one season):")
    print(pd.crosstab(df["race"], df["season"], normalize="index").reindex(columns=SEASONS).round(2))

    # Scatter of the label space with the two cut lines.
    Path(a.plot).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    s = df.sample(min(len(df), 4000), random_state=0)
    ax.scatter(s["hue"], s["L"], s=4, alpha=0.35, c="#3B6FB6", linewidths=0)
    ax.axvline(meta["hue_thresh"], color="#555555", lw=1)
    ax.axhline(meta["L_thresh"], color="#555555", lw=1)
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    for name, x, y in [("Summer", xmin, ymax), ("Spring", xmax, ymax),
                       ("Winter", xmin, ymin), ("Autumn", xmax, ymin)]:
        ax.text(x, y, f" {name} ", ha="left" if x == xmin else "right",
                va="top" if y == ymax else "bottom", fontsize=10, color="#222222")
    ax.set_xlabel("Hue angle (deg)   cool  <->  warm")
    ax.set_ylabel("L* (lightness)   deep  <->  light")
    ax.set_title("Each face in skin-color space", fontsize=11)
    _common.style_axes(ax)
    fig.tight_layout()
    fig.savefig(a.plot, dpi=150)
    print(f"\nSaved {a.out}, {a.meta}, {a.plot}")


if __name__ == "__main__":
    main()
