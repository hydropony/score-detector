"""Read all fields of one screen from one frame, keyed by alliance colour."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .layout import OVERLAY, OVERLAY_SIDES, RESULTS, RESULTS_SIDES, Box, Field
from .ocr import Read, normalize_match_name, read_field

COLOR_MARGIN = 25  # min |R-B| of a panel's median colour to call it red or blue


@dataclass
class ScreenRead:
    t: float  # video time, seconds
    reads: dict[str, Read] = field(default_factory=dict)  # keys use blue_/red_
    blue_left: bool | None = None  # None: side colours could not be determined

    def value(self, name: str) -> int | None:
        r = self.reads.get(name)
        return r.value if r else None

    def text(self, name: str) -> str:
        r = self.reads.get(name)
        return r.text if r else ""

    @property
    def match(self) -> str | None:
        return normalize_match_name(self.text("match_name"))

    def as_dict(self) -> dict[str, str]:
        return {k: v.text for k, v in self.reads.items()}


def panel_color(frame: np.ndarray, box: Box) -> str | None:
    b, _g, r = np.median(box.crop(frame).reshape(-1, 3), axis=0)
    if b - r > COLOR_MARGIN:
        return "blue"
    if r - b > COLOR_MARGIN:
        return "red"
    return None


def blue_on_left(frame: np.ndarray, sides: tuple[Box, Box]) -> bool | None:
    left, right = panel_color(frame, sides[0]), panel_color(frame, sides[1])
    score = {"blue": 1, "red": -1, None: 0}[left] - {"blue": 1, "red": -1, None: 0}[right]
    return True if score > 0 else False if score < 0 else None


def _color_key(name: str, blue_left: bool) -> str:
    """left_x/right_x -> blue_x/red_x."""
    for side in ("left", "right"):
        if name.startswith(side + "_"):
            is_blue = (side == "left") == blue_left
            return ("blue_" if is_blue else "red_") + name[len(side) + 1 :]
    return name


def color_field_name(name: str, blue_left: bool = True) -> str:
    return _color_key(name, blue_left)


def _read(frame, t, fields: dict[str, Field], sides, names: list[str] | None) -> ScreenRead:
    bl = blue_on_left(frame, sides)
    keys = names or [_color_key(n, True) for n in fields]
    # Requested names are colour-keyed; translate back to the layout's sides.
    eff = True if bl is None else bl
    side_of = {_color_key(n, eff): n for n in fields}
    reads = {k: read_field(frame, fields[side_of[k]]) for k in keys}
    return ScreenRead(t, reads, bl)


def read_overlay(frame: np.ndarray, t: float, names: list[str] | None = None) -> ScreenRead:
    """Names are colour keys, e.g. "blue_score", "red_team1", "timer", "match_name"."""
    return _read(frame, t, OVERLAY, OVERLAY_SIDES, names)


def read_results(frame: np.ndarray, t: float, names: list[str] | None = None) -> ScreenRead:
    return _read(frame, t, RESULTS, RESULTS_SIDES, names)


def colored_layout(fields: dict[str, Field], blue_left: bool) -> dict[str, Field]:
    """Layout with colour keys, for drawing debug frames with correct labels."""
    return {_color_key(n, blue_left): f for n, f in fields.items()}
