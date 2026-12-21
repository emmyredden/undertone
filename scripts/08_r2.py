"""R^2 for the model's side output: how well it predicts each face's
measured lightness (L*) and hue angle on the test set.

    python scripts/08_r2.py --run runs/exp1
    python scripts/08_r2.py --run runs/exp2_lightaug
"""
import argparse
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import r2_score, mean_absolute_error

from undertone.model import build_transforms, load_checkpoint, pick_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/exp1")
    ap.add_argument("--labels", default="data/labels.csv")
    ap.add_argument("--splits", default="data/splits.csv")
    a = ap.parse_args()

    device = pick_device("auto")
    model, ckpt = load_checkpoint(Path(a.run) / "best.pt", device)
    tf = build_transforms(ckpt["img_size"], train=False)
    norm = ckpt["norm"]

    df = pd.read_csv(a.labels).merge(pd.read_csv(a.splits), on="path")
    test = df[df["split"] == "test"].reset_index(drop=True)

    preds = []
    with torch.no_grad():
        for i in range(0, len(test), 64):
            x = torch.stack([tf(Image.open(p).convert("RGB")) for p in test["path"][i:i + 64]]).to(device)
            preds.append(model(x)[1].cpu().numpy())
    reg = np.concatenate(preds)
    L_pred = reg[:, 0] * norm["L_std"] + norm["L_mean"]
    hue_pred = reg[:, 1] * norm["hue_std"] + norm["hue_mean"]

    print(f"Test faces: {len(test)}")
    print(f"Lightness (L*): R^2 = {r2_score(test['L'], L_pred):.3f}, "
          f"typical error = {mean_absolute_error(test['L'], L_pred):.1f} L* units")
    print(f"Hue angle:      R^2 = {r2_score(test['hue'], hue_pred):.3f}, "
          f"typical error = {mean_absolute_error(test['hue'], hue_pred):.1f} degrees")


if __name__ == "__main__":
    main()
