"""Fixed screen regions, stored as fractions of frame width/height.

Fields are named left_/right_; readers map them to blue/red by panel colour.

Coordinates were measured on 1920x1080 frames from the downloaded stream and are
converted to fractions so any resolution works.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

REF_W, REF_H = 1920, 1080


@dataclass(frozen=True)
class Box:
    """Rectangle in fractional coordinates (0..1)."""

    x0: float
    y0: float
    x1: float
    y1: float

    @classmethod
    def px(cls, x0: int, y0: int, x1: int, y1: int) -> "Box":
        """Build from pixel coordinates on the 1920x1080 reference frame."""
        return cls(x0 / REF_W, y0 / REF_H, x1 / REF_W, y1 / REF_H)

    def to_px(self, w: int, h: int) -> tuple[int, int, int, int]:
        return (round(self.x0 * w), round(self.y0 * h), round(self.x1 * w), round(self.y1 * h))

    def crop(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = self.to_px(w, h)
        return frame[y0:y1, x0:x1]


# Text style of a region; drives OCR preprocessing.
LIGHT_ON_DARK = "light_on_dark"  # white digits on red/blue/black
DARK_ON_LIGHT = "dark_on_light"  # black digits on white/yellow/light table


@dataclass(frozen=True)
class Field:
    box: Box
    style: str
    kind: str = "digits"  # "digits" or "text"


# --- Screen 1: in-match overlay (bottom bar) -------------------------------------

OVERLAY = {
    "match_name": Field(Box.px(1100, 836, 1585, 892), LIGHT_ON_DARK, "text"),
    "left_team1": Field(Box.px(514, 938, 638, 988), DARK_ON_LIGHT),
    "left_team2": Field(Box.px(514, 1016, 638, 1066), DARK_ON_LIGHT),
    "left_score": Field(Box.px(660, 978, 850, 1072), LIGHT_ON_DARK),
    "right_score": Field(Box.px(1080, 978, 1280, 1072), LIGHT_ON_DARK),
    "right_team1": Field(Box.px(1292, 938, 1420, 988), DARK_ON_LIGHT),
    "right_team2": Field(Box.px(1292, 1016, 1420, 1066), DARK_ON_LIGHT),
    "timer": Field(Box.px(868, 955, 1062, 1040), DARK_ON_LIGHT, "timer"),
}

# Panels whose colour tells which alliance is on which side (the overlay is
# sometimes shown red-left). Sampled inside the score boxes.
OVERLAY_SIDES = (Box.px(660, 978, 850, 1072), Box.px(1080, 978, 1280, 1072))

# Icon above the match timer: robot (auto), hand (transition), gamepad (teleop).
OVERLAY_ICON = Box.px(920, 900, 1010, 960)
# Event logo at the left of the overlay header; confirms the overlay is present.
OVERLAY_LOGO = Box.px(8, 830, 278, 896)

# --- Screen 2: post-match results ------------------------------------------------

_ROWS = ["leave_park", "hive", "flower", "garden", "foul"]
_ROW_Y = [(320, 382), (384, 446), (449, 511), (514, 576), (579, 641)]

RESULTS = {
    "match_name": Field(Box.px(600, 6, 1400, 68), LIGHT_ON_DARK, "text"),
    "left_final": Field(Box.px(640, 172, 930, 298), LIGHT_ON_DARK),
    "right_final": Field(Box.px(1000, 172, 1290, 298), LIGHT_ON_DARK),
    "left_team1": Field(Box.px(140, 458, 300, 518), LIGHT_ON_DARK),
    "left_team2": Field(Box.px(140, 548, 300, 608), LIGHT_ON_DARK),
    "right_team1": Field(Box.px(1470, 458, 1630, 518), LIGHT_ON_DARK),
    "right_team2": Field(Box.px(1470, 548, 1630, 608), LIGHT_ON_DARK),
}
for _name, (_y0, _y1) in zip(_ROWS, _ROW_Y):
    RESULTS[f"left_{_name}"] = Field(Box.px(610, _y0, 775, _y1), DARK_ON_LIGHT)
    RESULTS[f"right_{_name}"] = Field(Box.px(1170, _y0, 1325, _y1), DARK_ON_LIGHT)

BREAKDOWN = _ROWS

# Background left/right of the big final scores, for the colour check.
RESULTS_SIDES = (Box.px(610, 90, 960, 170), Box.px(970, 90, 1320, 170))

# Logo at the top-left of the results screen and the "LEAVE & PARK" label.
RESULTS_LOGO = Box.px(8, 4, 318, 72)
RESULTS_LABEL = Box.px(800, 322, 1130, 378)
