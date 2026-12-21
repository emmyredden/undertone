"""Export a trained model for the in-browser demo (docs/ folder, served by GitHub Pages).

    pip install onnx
    python scripts/09_export_web.py --run runs/exp2_lightaug

Writes docs/model.onnx (the network) and docs/meta.json (season names, image size,
and the skin-measurement settings used in the "How this result was made" panel).
"""
import argparse
import warnings
import json
from pathlib import Path

import _common  # noqa: F401
import torch
from torch import nn

from undertone.config import SKIN_REGIONS
from undertone.model import load_checkpoint

ROOT = Path(__file__).resolve().parents[1]


class SeasonLogits(nn.Module):
    """Wrap the model so the web version gets just the 4 season scores."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/exp2_lightaug")
    ap.add_argument("--out", default=str(ROOT / "docs"))
    a = ap.parse_args()

    warnings.filterwarnings("ignore", category=DeprecationWarning)
    model, ckpt = load_checkpoint(Path(a.run) / "best.pt", "cpu")
    wrapped = SeasonLogits(model).eval()
    size = ckpt["img_size"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    dummy = torch.randn(1, 3, size, size)
    torch.onnx.export(wrapped, dummy, out / "model.onnx", input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)
    meta = {"classes": ckpt["classes"], "img_size": size,
            # for the "How this result was made" skin measurement in the browser
            "L_thresh": ckpt["L_thresh"], "hue_thresh": ckpt["hue_thresh"],
            "skin_regions": SKIN_REGIONS}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    mb = (out / "model.onnx").stat().st_size / 1e6
    print(f"Saved {out / 'model.onnx'} ({mb:.0f} MB) and {out / 'meta.json'}")
    if mb > 95:
        print("Warning: GitHub rejects files over 100 MB.")


if __name__ == "__main__":
    main()
