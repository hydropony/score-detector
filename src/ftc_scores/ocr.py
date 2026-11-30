"""Crop preprocessing and Tesseract reads for single fields."""

from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np
import pytesseract

from .layout import DARK_ON_LIGHT, LIGHT_ON_DARK, Field

TARGET_HEIGHT = 96  # crops are rescaled to this height before thresholding
TEXT_HEIGHT = 40  # glyph height handed to Tesseract
PAD = 12


@dataclass(frozen=True)
class Read:
    text: str  # normalised string ("" if nothing usable)
    conf: float  # 0..100, mean Tesseract word confidence

    @property
    def value(self) -> int | None:
        return int(self.text) if self.text.isdigit() else None


def binarize(crop: np.ndarray, style: str) -> np.ndarray:
    """Return a black-text-on-white binary image suitable for Tesseract.

    Light-on-dark: the min over BGR channels is high only for white text, low for
    saturated red/blue/black backgrounds. Dark-on-light: the max over channels is
    low only for black text; white, yellow and the light-blue watermark on the
    results table all stay high.
    """
    scale = TARGET_HEIGHT / max(crop.shape[0], 1)
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    if style == LIGHT_ON_DARK:
        chan = crop.min(axis=2)
        _, bw = cv2.threshold(chan, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    elif style == DARK_ON_LIGHT:
        chan = crop.max(axis=2)
        _, bw = cv2.threshold(chan, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        raise ValueError(style)
    bw = _clear_border_blobs(bw)
    bw = _normalize_text_height(bw)
    return cv2.copyMakeBorder(bw, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=255)


def _normalize_text_height(bw: np.ndarray) -> np.ndarray:
    """Crop to the ink and rescale so glyphs are ~TEXT_HEIGHT px tall.

    Tesseract is noticeably less reliable on very large glyphs (e.g. a bold "5"
    read as "9"), so the glyph size, not the crop size, is what gets normalised.
    """
    ys, xs = np.nonzero(bw == 0)
    if len(ys) == 0:
        return bw
    bw = bw[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    scale = TEXT_HEIGHT / bw.shape[0]
    bw = cv2.resize(bw, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    _, bw = cv2.threshold(bw, 127, 255, cv2.THRESH_BINARY)
    return bw


def _clear_border_blobs(bw: np.ndarray) -> np.ndarray:
    """Remove dark components touching the crop edge (box borders, icon slivers)."""
    inv = 255 - bw
    n, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    h, w = bw.shape
    out = bw.copy()
    for i in range(1, n):
        x, y, cw, ch, _area = stats[i]
        touches = x == 0 or y == 0 or x + cw >= w or y + ch >= h
        # Keep tall glyphs that only clip the top/bottom slightly; drop thin edge junk.
        if touches and not (ch > 0.45 * h and x > 0 and x + cw < w):
            out[labels == i] = 255
    return out


def _tesseract(img: np.ndarray, config: str) -> tuple[str, float]:
    data = pytesseract.image_to_data(img, config=config, output_type=pytesseract.Output.DICT)
    words, confs = [], []
    for txt, conf in zip(data["text"], data["conf"]):
        if txt.strip():
            words.append(txt.strip())
            confs.append(float(conf))
    return " ".join(words), (sum(confs) / len(confs) if confs else 0.0)


def read_digits(crop: np.ndarray, style: str) -> Read:
    img = binarize(crop, style)
    text, conf = _tesseract(img, "--psm 7 -c tessedit_char_whitelist=0123456789")
    return Read(re.sub(r"\D", "", text), conf)


def read_timer(crop: np.ndarray, style: str) -> Read:
    img = binarize(crop, style)
    text, conf = _tesseract(img, "--psm 7 -c tessedit_char_whitelist=0123456789:")
    digits = re.sub(r"\D", "", text)
    if len(digits) >= 3:
        digits = digits[-3:]
        return Read(f"{digits[0]}:{digits[1:]}", conf)
    return Read("", conf)


def read_text(crop: np.ndarray, style: str) -> Read:
    img = binarize(crop, style)
    text, conf = _tesseract(img, "--psm 7")
    return Read(text, conf)


def read_field(frame: np.ndarray, field: Field) -> Read:
    crop = field.box.crop(frame)
    if field.kind == "digits":
        return read_digits(crop, field.style)
    if field.kind == "timer":
        return read_timer(crop, field.style)
    return read_text(crop, field.style)


# --- match names ----------------------------------------------------------------

_QUAL = re.compile(r"qual\w*\s+(\d+)\s*(?:of|0f|o f)\s*(\d+)", re.I)


def normalize_match_name(raw: str) -> str | None:
    """Map OCR text of the header to a canonical key, e.g. "Q19/23".

    Non-qualification names (playoffs) are kept as a cleaned string so they can
    still be grouped; unknown formats return the cleaned text.
    """
    s = re.sub(r"\s+", " ", raw).strip()
    if not s:
        return None
    m = _QUAL.search(s)
    if m:
        return f"Qualification {int(m.group(1))} of {int(m.group(2))}"
    cleaned = re.sub(r"[^\w\- ]", "", s).strip()
    return cleaned or None
