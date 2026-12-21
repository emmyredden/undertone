"""Find and crop a face from an arbitrary photo so it looks like a UTKFace crop."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import cv2

_CASCADE = None


_XML = "haarcascade_frontalface_default.xml"


def _cascade():
    """OpenCV 4.x ships the Haar model in cv2.data; OpenCV 5 dropped it, so we
    bundle a copy (Intel open-source license, see the file header)."""
    global _CASCADE
    if not hasattr(cv2, "CascadeClassifier"):
        raise RuntimeError("This OpenCV build has no face detector. Fix: "
                           "pip uninstall -y opencv-python && pip install opencv-contrib-python")
    if _CASCADE is None:
        candidates = [Path(__file__).parent / "assets" / _XML]
        if getattr(cv2, "data", None) is not None and hasattr(cv2.data, "haarcascades"):
            candidates.insert(0, Path(cv2.data.haarcascades) / _XML)
        for p in candidates:
            if p.exists():
                c = cv2.CascadeClassifier(str(p))
                if not c.empty():
                    _CASCADE = c
                    break
        else:
            raise RuntimeError("No face detector model found; pass detect_face=False or add "
                               f"{_XML} to undertone/assets/")
    return _CASCADE


def crop_face(img_rgb: np.ndarray, out_size: int = 200, margin: float = 0.25):
    """Return (crop, found). Picks the largest detected face, pads it to roughly
    match UTKFace framing, and resizes to out_size x out_size."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    faces = _cascade().detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return cv2.resize(img_rgb, (out_size, out_size), interpolation=cv2.INTER_AREA), False

    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    cx, cy = x + w / 2, y + h / 2 + 0.05 * h     # Haar boxes sit slightly high
    side = max(w, h) * (1 + 2 * margin)
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x1, y1 = x0 + int(round(side)), y0 + int(round(side))

    H, W = img_rgb.shape[:2]
    pad = max(0, -x0, -y0, x1 - W, y1 - H)
    if pad:
        img_rgb = cv2.copyMakeBorder(img_rgb, pad, pad, pad, pad, cv2.BORDER_REFLECT)
        x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
    crop = img_rgb[y0:y1, x0:x1]
    return cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA), True
