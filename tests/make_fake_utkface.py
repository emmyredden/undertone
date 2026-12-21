"""Make a tiny fake UTKFace-style dataset (cartoon faces) to smoke-test the pipeline
without the real data. Not for training a real model.

    python tests/make_fake_utkface.py --out /tmp/fake_utk --n 1200
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from skimage.color import lab2rgb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/fake_utk")
    ap.add_argument("--n", type=int, default=1200)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for i in range(a.n):
        L = rng.uniform(28, 80); hue = rng.uniform(42, 72); C = rng.uniform(14, 28)
        lab = np.array([[[L, C * np.cos(np.radians(hue)), C * np.sin(np.radians(hue))]]])
        skin = (np.clip(lab2rgb(lab)[0, 0], 0, 1) * 255).astype(int).tolist()
        img = np.full((200, 200, 3), rng.integers(60, 220, 3), dtype=np.uint8)
        hair = rng.integers(10, 120, 3).tolist()
        cv2.ellipse(img, (100, 85), (72, 70), 0, 180, 360, hair, -1)        # hair cap
        cv2.ellipse(img, (100, 110), (66, 85), 0, 0, 360, skin, -1)         # face
        for ex in (72, 128):
            cv2.ellipse(img, (ex, 88), (10, 5), 0, 0, 360, (40, 30, 25), -1)  # eyes
        cv2.ellipse(img, (100, 160), (18, 6), 0, 0, 360, (150, 70, 70), -1)  # mouth
        img = cv2.GaussianBlur(img, (5, 5), 0)
        noise = rng.normal(0, 4, img.shape)
        img = np.clip(img * rng.uniform(0.92, 1.08) + noise, 0, 255).astype(np.uint8)
        age, g, r = rng.integers(1, 90), rng.integers(0, 2), rng.integers(0, 5)
        name = f"{age}_{g}_{r}_2017011{i:08d}.jpg.chip.jpg"
        cv2.imwrite(str(out / name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print(f"Wrote {a.n} fake faces to {out}")


if __name__ == "__main__":
    main()
