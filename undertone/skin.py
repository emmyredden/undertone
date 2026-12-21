"""Measure skin color from a face crop.

Pipeline for one image:
  1. Take fixed regions (cheeks + forehead) of the aligned face crop.
  2. Keep only pixels that look like skin (YCrCb rule) to drop hair, eyes, glasses.
  3. Convert to CIELAB and trim the darkest/brightest 10% (shadows, shine).
  4. Report median L*, a*, b* plus derived values:
       hue angle h = atan2(b*, a*)  -> undertone proxy (higher = yellower/warmer,
                                       lower = pinker/cooler)
       ITA = atan((L* - 50) / b*)   -> standard dermatology lightness angle
       chroma C = sqrt(a*^2 + b*^2) -> how saturated the skin is (bright vs soft)
"""
from __future__ import annotations

import numpy as np
import cv2
from skimage.color import rgb2lab

from .config import SKIN_REGIONS


def load_rgb(path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def gray_world(img: np.ndarray) -> np.ndarray:
    """Simple white balance: scale channels so the image averages to gray.
    Helps with strong color casts, but can over-correct close-up faces where
    skin fills most of the frame. Compare with/without on your hand labels."""
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(axis=0)
    f *= means.mean() / np.maximum(means, 1e-6)
    return np.clip(f, 0, 255).astype(np.uint8)


def region_mask(shape, regions=SKIN_REGIONS) -> np.ndarray:
    h, w = shape[:2]
    m = np.zeros((h, w), dtype=bool)
    for x0, y0, x1, y1 in regions.values():
        m[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = True
    return m


def skin_mask_ycrcb(img: np.ndarray) -> np.ndarray:
    """Pixel-level skin detector. Ranges are a bit wider than the classic
    Chai & Ngan thresholds so very light and very dark skin are not dropped."""
    ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
    y, cr, cb = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    return (cr >= 130) & (cr <= 180) & (cb >= 75) & (cb <= 135) & (y > 20) & (y < 250)


def _to_lab(pixels_rgb: np.ndarray) -> np.ndarray:
    return rgb2lab(pixels_rgb.reshape(1, -1, 3).astype(np.float64) / 255.0).reshape(-1, 3)


def measure_skin(img: np.ndarray, regions=SKIN_REGIONS, white_balance: bool = False,
                 min_pixels: int = 50) -> dict:
    """Return skin color measurements and lighting/quality stats for one face."""
    if white_balance:
        img = gray_world(img)

    roi = region_mask(img.shape, regions)
    skin = roi & skin_mask_ycrcb(img)
    skin_frac = float(skin.sum() / max(roi.sum(), 1))
    used_fallback = bool(skin.sum() < min_pixels)
    sel = roi if used_fallback else skin

    lab = _to_lab(img[sel])
    lo, hi = np.percentile(lab[:, 0], [10, 90])
    keep = (lab[:, 0] >= lo) & (lab[:, 0] <= hi)
    if keep.sum() >= 10:
        lab = lab[keep]

    L, a, b = np.median(lab, axis=0)
    small = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA)
    whole = _to_lab(small.reshape(-1, 3))

    return {
        "L": float(L), "a": float(a), "b": float(b),
        "chroma": float(np.hypot(a, b)),
        "hue": float(np.degrees(np.arctan2(b, a))),
        "ita": float(np.degrees(np.arctan2(L - 50.0, b))),
        "skin_L_std": float(lab[:, 0].std()),      # uneven lighting / shadows
        "skin_frac": skin_frac,                    # how much of ROI looked like skin
        "used_fallback": used_fallback,
        "img_L": float(whole[:, 0].mean()),        # overall exposure
        "img_a": float(whole[:, 1].mean()),        # overall color cast (green-red)
        "img_b": float(whole[:, 2].mean()),        # overall color cast (blue-yellow)
    }


def draw_regions(img: np.ndarray, regions=SKIN_REGIONS) -> np.ndarray:
    """Debug overlay: green boxes = sampling regions, magenta = pixels rejected as non-skin."""
    out = img.copy()
    roi = region_mask(img.shape, regions)
    rejected = roi & ~skin_mask_ycrcb(img)
    out[rejected] = (0.4 * out[rejected] + 0.6 * np.array([255, 0, 255])).astype(np.uint8)
    h, w = img.shape[:2]
    for x0, y0, x1, y1 in regions.values():
        cv2.rectangle(out, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)), (0, 255, 0), 1)
    return out
