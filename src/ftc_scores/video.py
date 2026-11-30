"""Video access: fast coarse sampling via ffmpeg, precise sampling via OpenCV."""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np


def parse_time(s: str) -> float:
    """'5:13:19', '13:19', '799.5' -> seconds."""
    parts = [float(p) for p in s.split(":")]
    t = 0.0
    for p in parts:
        t = t * 60 + p
    return t


def fmt_time(t: float) -> str:
    t = max(0.0, t)
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def probe(path: Path) -> tuple[float, int, int]:
    """Return (duration_s, width, height)."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height:format=duration", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout
    info = json.loads(out)
    st = info["streams"][0]
    return float(info["format"]["duration"]), int(st["width"]), int(st["height"])


def iter_coarse(
    path: Path, start: float, end: float, step: float, width: int = 960
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (t, frame) every ``step`` seconds in [start, end) using an ffmpeg pipe.

    Frames are downscaled to ``width`` px, which is plenty for template matching.
    """
    _, w0, h0 = probe(path)
    height = round(h0 * width / w0 / 2) * 2
    cmd = [
        "ffmpeg", "-loglevel", "error", "-nostdin",
        "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", str(path),
        "-an", "-vf", f"fps=1/{step},scale={width}:{height}",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    frame_bytes = width * height * 3
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        assert proc.stdout is not None
        i = 0
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            yield start + i * step, np.frombuffer(buf, np.uint8).reshape(height, width, 3)
            i += 1


class FrameGrabber:
    """Random access to full-resolution frames at given times."""

    def __init__(self, path: Path):
        self.path = path
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise OSError(f"cannot open {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0

    def close(self) -> None:
        self.cap.release()

    def __enter__(self) -> "FrameGrabber":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def frames(self, t0: float, t1: float, step: float) -> Iterator[tuple[float, np.ndarray]]:
        """Yield (t, frame) every ``step`` seconds in [t0, t1], decoding sequentially."""
        t0 = max(0.0, t0)
        self.cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000)
        next_t = t0
        while next_t <= t1 + 1e-6:
            if not self.cap.grab():
                return
            t = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if t + 0.5 / self.fps >= next_t:
                ok, frame = self.cap.retrieve()
                if not ok:
                    return
                yield t, frame
                while next_t <= t + 1e-6:
                    next_t += step

    def frame_at(self, t: float) -> np.ndarray | None:
        for _, f in self.frames(t, t, 1.0):
            return f
        return None


def safe_name(s: str) -> str:
    return re.sub(r"[^\w\-]+", "_", s).strip("_")
