"""Draw calibration boxes and readings on frames."""

from __future__ import annotations

from collections.abc import Mapping

import cv2
import numpy as np

from .readers import colored_layout
from .layout import (
    OVERLAY,
    OVERLAY_ICON,
    OVERLAY_LOGO,
    RESULTS,
    RESULTS_LABEL,
    RESULTS_LOGO,
    Box,
    Field,
)


def _draw_box(img: np.ndarray, box: Box, color, label: str | None = None) -> None:
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box.to_px(w, h)
    cv2.rectangle(img, (x0, y0), (x1, y1), color, 2)
    if label:
        scale = max(0.45, w / 1920 * 0.6)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        ty = y0 - 4 if y0 - th - 6 > 0 else y1 + th + 4
        cv2.rectangle(img, (x0, ty - th - 3), (x0 + tw + 4, ty + 3), (0, 0, 0), -1)
        cv2.putText(img, label, (x0 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def annotate(
    frame: np.ndarray,
    screen: str,
    values: Mapping[str, object] | None = None,
    title: str | None = None,
    blue_left: bool | None = True,
) -> np.ndarray:
    """Return a copy of ``frame`` with the crop boxes for ``screen`` drawn on it.

    ``screen`` is "overlay" or "results"; ``values`` optionally labels each box
    with the value that was read from it. Boxes are labelled blue_/red_ according
    to ``blue_left`` (None: unknown orientation, labelled left_/right_).
    """
    img = frame.copy()
    fields: Mapping[str, Field]
    if screen == "overlay":
        fields = OVERLAY
        _draw_box(img, OVERLAY_ICON, (255, 0, 255), "icon")
        _draw_box(img, OVERLAY_LOGO, (255, 0, 255), "logo")
    else:
        fields = RESULTS
        _draw_box(img, RESULTS_LOGO, (255, 0, 255), "logo")
        _draw_box(img, RESULTS_LABEL, (255, 0, 255), "label")
    if blue_left is not None:
        fields = colored_layout(dict(fields), blue_left)
    for name, field in fields.items():
        label = name
        if values is not None and name in values:
            label = f"{name}={values[name]}"
        _draw_box(img, field.box, (0, 255, 0), label)
    if title:
        cv2.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(img, title, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
    return img
