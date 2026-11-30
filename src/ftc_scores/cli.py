"""Command-line entry point: ``uv run ftc-scores <command> ...``."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import cv2

from .debug import annotate
from .detect import Screen, classify, save_template
from .pairing import pair
from .readers import read_overlay, read_results
from .report import write_csv, write_report, write_xlsx
from .scan import scan
from .video import FrameGrabber, fmt_time, parse_time

DEFAULT_URL = "https://www.youtube.com/watch?v=7IL1FFmmytY"


def cmd_download(a: argparse.Namespace) -> None:
    import yt_dlp

    a.out.parent.mkdir(parents=True, exist_ok=True)
    opts = {
        # Video only, H.264 preferred (fast to decode), at the requested height.
        "format": f"bv*[height={a.height}][vcodec^=avc1]/bv*[height<={a.height}]",
        "outtmpl": str(a.out),
        "noplaylist": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([a.url])


def cmd_calibrate(a: argparse.Namespace) -> None:
    """Grab frames at given times, draw crop boxes, print what is read."""
    a.out.mkdir(parents=True, exist_ok=True)
    with FrameGrabber(a.video) as g:
        for ts in a.at:
            t = parse_time(ts)
            frame = g.frame_at(t)
            if frame is None:
                print(f"{ts}: no frame")
                continue
            c = classify(frame)
            scores = " ".join(f"{k}={v:.2f}" for k, v in c.scores.items())
            screen = "results" if c.screen == Screen.RESULTS else "overlay"
            reader = read_results if screen == "results" else read_overlay
            r = reader(frame, t)
            print(f"{fmt_time(t)}  screen={c.screen.value}  [{scores}]")
            side = {True: "blue-left", False: "red-left", None: "unknown"}[r.blue_left]
            print(f"  match={r.match!r}  orientation={side}")
            for k, v in r.reads.items():
                print(f"  {k:16s} {v.text!r:28s} conf={v.conf:.0f}")
            base = a.out / f"calib_{ts.replace(':', '-')}"
            cv2.imwrite(f"{base}_raw.png", frame)
            cv2.imwrite(f"{base}_{screen}.png", annotate(frame, screen, r.as_dict(), f"{fmt_time(t)} {c.screen.value}", r.blue_left))
    print(f"annotated frames in {a.out}")


def cmd_make_templates(a: argparse.Namespace) -> None:
    spec = {
        "auto": ["icon_auto"],
        "transition": ["icon_transition", "overlay_logo"],
        "teleop": ["icon_teleop"],
        "results": ["results_logo", "results_label"],
    }
    with FrameGrabber(a.video) as g:
        for key, names in spec.items():
            frame = g.frame_at(parse_time(getattr(a, key)))
            if frame is None:
                sys.exit(f"no frame at {getattr(a, key)}")
            for n in names:
                print("wrote", save_template(frame, n))


def cmd_scan(a: argparse.Namespace) -> None:
    a.out.mkdir(parents=True, exist_ok=True)
    transitions, results, _ = scan(
        a.video,
        a.out,
        step=a.step,
        fine_step=a.fine_step,
        start=parse_time(a.start) if a.start else 0.0,
        end=parse_time(a.end) if a.end else None,
        workers=a.workers,
        debug=a.debug,
        progress=print,
    )
    rows, lines = pair(transitions, results)
    write_csv(rows, a.out / "matches.csv")
    write_xlsx(rows, a.out / "matches.xlsx")
    print()
    print(write_report(rows, lines, a.out / "report.txt"))
    print(f"wrote {a.out / 'matches.csv'}, {a.out / 'matches.xlsx'}, frames in {a.out / 'frames'}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="ftc-scores", description=__doc__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("download", help="download the stream (video only)")
    d.add_argument("--url", default=DEFAULT_URL)
    d.add_argument("--height", type=int, default=1080, choices=[720, 1080])
    d.add_argument("--out", type=Path, default=Path("data/stream.mp4"))
    d.set_defaults(func=cmd_download)

    c = sub.add_parser("calibrate", help="draw crop boxes and OCR results on frames at given times")
    c.add_argument("video", type=Path)
    c.add_argument("--at", action="append", required=True, help="time, e.g. 5:13:19 (repeatable)")
    c.add_argument("--out", type=Path, default=Path("out/calibration"))
    c.set_defaults(func=cmd_calibrate)

    m = sub.add_parser("make-templates", help="cut reference crops for screen detection")
    m.add_argument("video", type=Path)
    m.add_argument("--auto", default="5:13:10", help="time showing the auto (robot) icon")
    m.add_argument("--transition", default="5:13:19", help="time showing the hand icon")
    m.add_argument("--teleop", default="5:14:00", help="time showing the teleop (gamepad) icon")
    m.add_argument("--results", default="5:17:36", help="time showing a results screen")
    m.set_defaults(func=cmd_make_templates)

    s = sub.add_parser("scan", help="scan the video and write the match table")
    s.add_argument("video", type=Path)
    s.add_argument("--out", type=Path, default=Path("out"))
    s.add_argument("--step", type=float, default=1.0, help="coarse sampling step, s")
    s.add_argument("--fine-step", type=float, default=0.25, help="sampling step around transitions, s")
    s.add_argument("--start", help="only scan from this time (e.g. 5:10:00)")
    s.add_argument("--end", help="only scan up to this time")
    s.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    s.add_argument("--debug", action="store_true", help="save every sampled frame with crop boxes drawn")
    s.set_defaults(func=cmd_scan)

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(message)s")
    a.func(a)


if __name__ == "__main__":
    main()
