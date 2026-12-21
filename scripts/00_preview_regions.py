"""Save a grid showing where skin is sampled on random faces.

Green boxes = sampling regions. Magenta = pixels inside a box rejected as non-skin.
If boxes land on hair/eyes/background a lot, edit SKIN_REGIONS in undertone/config.py.

    python scripts/00_preview_regions.py --data-dir data/UTKFace --n 24
"""
import argparse

import _common  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from undertone.data import list_images, stratified_sample
from undertone.skin import load_rgb, draw_regions, measure_skin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/UTKFace")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--out", default="outputs/region_preview.png")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    df = list_images(a.data_dir)
    # spread the sample across races so you check the regions on every group
    sample = stratified_sample(df, "race", -(-a.n // 5), a.seed).head(a.n)
    cols = 6
    rows = -(-len(sample) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.5))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, r) in zip(axes.ravel(), sample.iterrows()):
        img = load_rgb(r["path"])
        m = measure_skin(img)
        ax.imshow(draw_regions(img))
        ax.set_title(f"{r['race']} {r['age']}\nL={m['L']:.0f} h={m['hue']:.0f} skin={m['skin_frac']:.0%}",
                     fontsize=7)
    from pathlib import Path
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(a.out, dpi=120)
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()
