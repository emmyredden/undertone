"""Goal 5: photo in, season out.

    python scripts/07_predict.py path/to/selfie.jpg --checkpoint runs/exp1/best.pt
"""
import argparse
import json

import _common  # noqa: F401
from undertone import predict_season


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--checkpoint", default="runs/exp1/best.pt")
    ap.add_argument("--no-detect", action="store_true", help="image is already a cropped face")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    for path in a.images:
        r = predict_season(path, checkpoint=a.checkpoint, detect_face=not a.no_detect)
        if a.json:
            print(json.dumps({"image": path, **r}, indent=2))
            continue
        print(f"\n{path}")
        print(f"  Season:     {r['season']}  ({r['confidence']:.0%} confident)")
        print(f"  Undertone:  {r['undertone']}, depth: {r['depth']}")
        print(f"  All:        " + ", ".join(f"{k} {v:.0%}" for k, v in r["probabilities"].items()))
        print(f"  Palette:    " + ", ".join(r["palette"]["colors"]))
        print(f"  Metals:     " + ", ".join(r["palette"]["metals"]))
        for w in r["warnings"]:
            print(f"  ! {w}")


if __name__ == "__main__":
    main()
