"""Turn skin measurements into season labels.

Rule:
  warm  if hue angle >= hue threshold, else cool
  light if L*        >= L threshold,   else deep
  (warm, light)=Spring  (cool, light)=Summer  (warm, deep)=Autumn  (cool, deep)=Winter

Default thresholds are dataset medians, which gives roughly balanced classes.
Once you have hand labels, fit_thresholds() picks the cut points that agree
with you best, which is the better choice.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import SEASON_AXES, AXES_TO_SEASON


def robust_scale(x: pd.Series) -> float:
    mad = np.median(np.abs(x - np.median(x)))
    return float(1.4826 * mad) if mad > 0 else float(x.std() or 1.0)


def find_unusable(df: pd.DataFrame, min_chroma: float = 5.0, hue_range=(0.0, 100.0)) -> pd.Series:
    """Reason a face can't be labeled, or '' if it's fine.
    - low chroma: black-and-white / washed-out photo, so hue angle is meaningless
    - hue out of range: real skin sits roughly between red (0) and yellow (90);
      outside that is a strong color cast or a bad crop."""
    reason = pd.Series("", index=df.index)
    reason[(df["hue"] < hue_range[0]) | (df["hue"] > hue_range[1])] = "hue out of skin range"
    reason[df["chroma"] < min_chroma] = "grayscale or washed out"
    return reason


def season_from_values(L, hue, L_thresh, hue_thresh):
    warm = np.asarray(hue) >= hue_thresh
    light = np.asarray(L) >= L_thresh
    out = np.empty(warm.shape, dtype=object)
    for w in (True, False):
        for l in (True, False):
            out[(warm == w) & (light == l)] = AXES_TO_SEASON[("warm" if w else "cool",
                                                              "light" if l else "deep")]
    return out


def assign_seasons(df: pd.DataFrame, L_thresh=None, hue_thresh=None, margin: float = 0.15):
    """Add season / undertone / depth / confidence / ambiguous columns."""
    df = df.copy()
    L_thresh = float(df["L"].median()) if L_thresh is None else float(L_thresh)
    hue_thresh = float(df["hue"].median()) if hue_thresh is None else float(hue_thresh)
    sL, sh = robust_scale(df["L"]), robust_scale(df["hue"])

    df["season"] = season_from_values(df["L"], df["hue"], L_thresh, hue_thresh)
    df["undertone"] = np.where(df["hue"] >= hue_thresh, "warm", "cool")
    df["depth"] = np.where(df["L"] >= L_thresh, "light", "deep")
    zL = (df["L"] - L_thresh) / sL
    zh = (df["hue"] - hue_thresh) / sh
    # distance (in robust std units) to the nearest decision boundary
    df["confidence"] = np.minimum(zL.abs(), zh.abs())
    df["ambiguous"] = df["confidence"] < margin
    meta = {"L_thresh": L_thresh, "hue_thresh": hue_thresh, "L_scale": sL,
            "hue_scale": sh, "margin": margin}
    return df, meta


def _best_cut(values: np.ndarray, is_high: np.ndarray) -> tuple[float, float]:
    cands = np.unique(np.percentile(values, np.linspace(2, 98, 193)))
    best_t, best_acc = float(np.median(values)), -1.0
    for t in cands:
        acc = float(((values >= t) == is_high).mean())
        if acc > best_acc:
            best_t, best_acc = float(t), acc
    return best_t, best_acc


def fit_thresholds(measured: pd.DataFrame, hand: pd.DataFrame) -> dict:
    """Choose L / hue cut points that best match hand-labeled seasons.
    `measured` needs path, L, hue; `hand` needs path, hand_season."""
    m = measured.merge(hand, on="path")
    m = m[m["hand_season"].isin(SEASON_AXES)]
    if len(m) < 20:
        raise ValueError(f"Only {len(m)} usable hand labels; label at least ~100 first.")
    warm = m["hand_season"].map(lambda s: SEASON_AXES[s][0] == "warm").to_numpy()
    light = m["hand_season"].map(lambda s: SEASON_AXES[s][1] == "light").to_numpy()
    h_t, h_acc = _best_cut(m["hue"].to_numpy(), warm)
    L_t, L_acc = _best_cut(m["L"].to_numpy(), light)
    return {"hue_thresh": h_t, "L_thresh": L_t, "undertone_agreement": h_acc,
            "depth_agreement": L_acc, "n": int(len(m))}
