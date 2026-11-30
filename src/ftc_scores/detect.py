"""Cheap screen classification by template matching small fixed regions."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .layout import OVERLAY_ICON, OVERLAY_LOGO, REF_H, REF_W, RESULTS_LABEL, RESULTS_LOGO, Box

TEMPLATE_DIR = Path(__file__).parent / "templates"

# name -> region the template was cut from
TEMPLATE_REGIONS: dict[str, Box] = {
    "overlay_logo": OVERLAY_LOGO,
    "icon_auto": OVERLAY_ICON,
    "icon_transition": OVERLAY_ICON,
    "icon_teleop": OVERLAY_ICON,
    "results_logo": RESULTS_LOGO,
    "results_label": RESULTS_LABEL,
}

SEARCH_PAD = 10  # px at reference resolution, tolerates small layout jitter
MATCH_THRESHOLD = 0.6


class Screen(str, Enum):
    AUTO = "auto"
    TRANSITION = "transition"
    TELEOP = "teleop"
    OVERLAY_OTHER = "overlay"  # overlay bar visible, but no recognised timer icon
    RESULTS = "results"
    OTHER = "other"


@dataclass(frozen=True)
class Classification:
    screen: Screen
    scores: dict[str, float]


def _gray_ref(frame: np.ndarray, box: Box, pad: int = 0) -> np.ndarray:
    """Crop ``box`` (+pad reference pixels) and rescale to reference resolution."""
    h, w = frame.shape[:2]
    sx, sy = w / REF_W, h / REF_H
    x0, y0, x1, y1 = box.to_px(w, h)
    p_x, p_y = round(pad * sx), round(pad * sy)
    x0, y0 = max(0, x0 - p_x), max(0, y0 - p_y)
    x1, y1 = min(w, x1 + p_x), min(h, y1 + p_y)
    crop = frame[y0:y1, x0:x1]
    if (w, h) != (REF_W, REF_H):
        crop = cv2.resize(crop, None, fx=1 / sx, fy=1 / sy, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)


@lru_cache(maxsize=1)
def load_templates() -> dict[str, np.ndarray]:
    out = {}
    for name in TEMPLATE_REGIONS:
        path = TEMPLATE_DIR / f"{name}.png"
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"missing template {path}; run `ftc-scores make-templates`")
        out[name] = img
    return out


def match_score(frame: np.ndarray, name: str) -> float:
    tmpl = load_templates()[name]
    region = _gray_ref(frame, TEMPLATE_REGIONS[name], SEARCH_PAD)
    if region.shape[0] < tmpl.shape[0] or region.shape[1] < tmpl.shape[1]:
        return 0.0
    res = cv2.matchTemplate(region, tmpl, cv2.TM_CCOEFF_NORMED)
    return float(np.nan_to_num(res.max()))


def classify(frame: np.ndarray) -> Classification:
    scores = {name: match_score(frame, name) for name in TEMPLATE_REGIONS}
    if scores["results_logo"] > MATCH_THRESHOLD and scores["results_label"] > MATCH_THRESHOLD:
        return Classification(Screen.RESULTS, scores)
    if scores["overlay_logo"] > MATCH_THRESHOLD:
        icons = {k: scores[f"icon_{k}"] for k in ("auto", "transition", "teleop")}
        best = max(icons, key=icons.get)
        if icons[best] > MATCH_THRESHOLD:
            return Classification(Screen(best), scores)
        return Classification(Screen.OVERLAY_OTHER, scores)
    return Classification(Screen.OTHER, scores)


def save_template(frame: np.ndarray, name: str) -> Path:
    TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)
    path = TEMPLATE_DIR / f"{name}.png"
    cv2.imwrite(str(path), _gray_ref(frame, TEMPLATE_REGIONS[name]))
    load_templates.cache_clear()
    return path
