"""The one function: photo in, season out."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .config import PALETTES, SEASON_AXES
from .face import crop_face
from .labels import season_from_values
from .model import build_transforms, load_checkpoint, pick_device
from .skin import load_rgb, measure_skin

DEFAULT_CHECKPOINT = Path("runs/exp1/best.pt")
_CACHE: dict = {}


def _get_model(checkpoint, device):
    key = (str(checkpoint), str(device))
    if key not in _CACHE:
        model, ckpt = load_checkpoint(checkpoint, device)
        _CACHE[key] = (model, ckpt, build_transforms(ckpt["img_size"], train=False))
    return _CACHE[key]


def predict_season(image, checkpoint=DEFAULT_CHECKPOINT, detect_face: bool = True,
                   device: str = "auto", return_crop: bool = False) -> dict:
    """
    image: file path, PIL image, or RGB numpy array.
    Returns a dict with the season, probabilities, undertone/depth, the
    direct skin measurement (as a sanity check), and a palette + metals.
    """
    if isinstance(image, (str, Path)):
        rgb = load_rgb(image)
    elif isinstance(image, Image.Image):
        rgb = np.asarray(image.convert("RGB"))
    else:
        rgb = np.asarray(image)[..., :3].astype(np.uint8)

    face_found = None
    if detect_face:
        rgb, face_found = crop_face(rgb)

    dev = pick_device(device)
    model, ckpt, tf = _get_model(checkpoint, dev)
    x = tf(Image.fromarray(rgb)).unsqueeze(0).to(dev)
    with torch.no_grad():
        logits, _ = model(x)
        probs = torch.softmax(logits, 1)[0].cpu().numpy()
    classes = ckpt["classes"]
    season = classes[int(probs.argmax())]

    # Rule-based measurement on the same crop, using the training thresholds.
    m = measure_skin(rgb, white_balance=ckpt.get("white_balance", False))
    measured = season_from_values([m["L"]], [m["hue"]], ckpt["L_thresh"], ckpt["hue_thresh"])[0]

    warnings = []
    if face_found is False:
        warnings.append("No face detected; used the whole image.")
    if m["chroma"] < 5:
        warnings.append("Photo looks black-and-white or washed out; undertone can't be judged reliably.")
    if probs.max() < 0.5:
        warnings.append("Low confidence: you may be between two seasons.")
    if measured != season:
        warnings.append(f"Direct skin measurement suggests {measured}; lighting may be affecting the photo.")

    undertone, depth = SEASON_AXES[season]
    out = {
        "season": season,
        "confidence": float(probs.max()),
        "probabilities": {c: round(float(p), 4) for c, p in zip(classes, probs)},
        "undertone": undertone,
        "depth": depth,
        "measured": {"season": measured, "L": round(m["L"], 2), "hue": round(m["hue"], 2),
                     "chroma": round(m["chroma"], 2)},
        "palette": PALETTES[season],
        "warnings": warnings,
    }
    if return_crop:
        out["face_crop"] = rgb          # the 200x200 face the model actually saw
        out["face_found"] = face_found
    return out
