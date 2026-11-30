"""Find transition and results screens in the video and read them."""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .debug import annotate
from .detect import Screen, classify
from .layout import BREAKDOWN
from .readers import ScreenRead, read_overlay, read_results
from .video import FrameGrabber, fmt_time, iter_coarse, probe, safe_name

log = logging.getLogger(__name__)

# A vote is "low confidence" below these.
MIN_AGREEMENT = 0.6
MIN_TESS_CONF = 70.0
MIN_VOTES = 2


# --- voting ---------------------------------------------------------------------


@dataclass
class Vote:
    value: str | None
    support: int  # reads agreeing with the winner
    total: int  # non-empty reads
    conf: float  # mean Tesseract confidence of the agreeing reads

    @property
    def int_value(self) -> int | None:
        return int(self.value) if self.value and self.value.isdigit() else None

    @property
    def low(self) -> bool:
        return (
            self.value is None
            or self.total < MIN_VOTES
            or self.support / self.total < MIN_AGREEMENT
            or self.conf < MIN_TESS_CONF
        )


def vote(reads: Iterable[ScreenRead], name: str) -> Vote:
    pairs = [(r.reads[name].text, r.reads[name].conf) for r in reads if name in r.reads]
    pairs = [(t, c) for t, c in pairs if t]
    if not pairs:
        return Vote(None, 0, 0, 0.0)
    winner, support = Counter(t for t, _ in pairs).most_common(1)[0]
    confs = [c for t, c in pairs if t == winner]
    return Vote(winner, support, len(pairs), sum(confs) / len(confs))


def vote_match(reads: Iterable[ScreenRead]) -> str | None:
    names = Counter(r.match for r in reads if r.match)
    return names.most_common(1)[0][0] if names else None


# --- coarse timeline ------------------------------------------------------------


def _classify_chunk(args: tuple[str, float, float, float]) -> list[tuple[float, str]]:
    path, start, end, step = args
    return [(t, classify(f).screen.value) for t, f in iter_coarse(Path(path), start, end, step)]


def coarse_timeline(
    video: Path,
    step: float,
    start: float,
    end: float | None,
    workers: int,
    cache: Path | None,
) -> list[tuple[float, Screen]]:
    duration, _, _ = probe(video)
    end = min(end or duration, duration)
    key = {"video": str(video.resolve()), "step": step, "start": start, "end": end}
    if cache and cache.exists():
        data = json.loads(cache.read_text())
        if data.get("key") == key:
            log.info("using cached timeline %s", cache)
            return [(t, Screen(s)) for t, s in data["points"]]
    # Chunks are aligned to the step so sample times are identical to a single pass.
    n_chunks = max(1, workers * 4)
    n_steps = int((end - start) / step)
    per = max(1, -(-n_steps // n_chunks))
    jobs = []
    for i in range(0, n_steps, per):
        a = start + i * step
        b = start + min(n_steps, i + per) * step
        jobs.append((str(video), a, b, step))
    points: list[tuple[float, str]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, res in enumerate(ex.map(_classify_chunk, jobs)):
            points.extend(res)
            log.info("coarse scan %d/%d chunks (up to %s)", i + 1, len(jobs), fmt_time(jobs[i][2]))
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"key": key, "points": points}))
    return [(t, Screen(s)) for t, s in points]


@dataclass
class Segment:
    screen: Screen
    start: float
    end: float


def segments(
    points: list[tuple[float, Screen]],
    screen: Screen,
    max_gap: float,
    bridge: frozenset[Screen] = frozenset({Screen.OTHER, Screen.OVERLAY_OTHER}),
) -> list[Segment]:
    """Runs of ``screen`` in the timeline.

    Two runs are merged when they are at most ``max_gap`` s apart and everything
    between them is in ``bridge`` (e.g. a production stinger cutting into the
    transition). A gap containing auto/teleop/results frames always splits.
    """
    out: list[Segment] = []
    clean_gap = True  # no non-bridge frames since the last run ended
    for t, s in points:
        if s == screen:
            if out and clean_gap and t - out[-1].end <= max_gap:
                out[-1].end = t
            else:
                out.append(Segment(screen, t, t))
            clean_gap = True
        elif s not in bridge:
            clean_gap = False
    return out


# --- events ---------------------------------------------------------------------


@dataclass
class TransitionEvent:
    start: float
    end: float
    match: str | None
    blue_auto: Vote
    red_auto: Vote
    blue_teams: list[Vote]
    red_teams: list[Vote]
    t_used: float | None
    first_blue: str | None  # first value seen in the transition, for reference
    first_red: str | None
    n_frames: int
    blue_left: bool | None = None
    frame_path: str | None = None
    timeline: list[dict] = field(default_factory=list)  # per-frame reads

    @property
    def changed(self) -> bool:
        return (self.first_blue, self.first_red) != (self.blue_auto.value, self.red_auto.value)


@dataclass
class ResultsEvent:
    start: float
    end: float
    match: str | None
    fields: dict[str, Vote]
    t_used: float | None
    n_frames: int
    blue_left: bool | None = None
    frame_path: str | None = None


def side_vote(reads: list[ScreenRead]) -> bool | None:
    sides = Counter(r.blue_left for r in reads if r.blue_left is not None)
    return sides.most_common(1)[0][0] if sides else None


def last_stable(reads: list[ScreenRead], name: str) -> tuple[Vote, float | None, str | None]:
    """Value of ``name`` in the last stable run of reads.

    Consecutive equal reads form runs; single-read runs are treated as OCR noise
    (unless nothing else exists). The last surviving run is the value the
    referees settled on before teleop started. Returns (vote, time of last frame
    in that run, first value seen).
    """
    seq = [(r.t, r.reads[name]) for r in reads if r.reads.get(name) and r.reads[name].text]
    if not seq:
        return Vote(None, 0, 0, 0.0), None, None
    runs: list[list[tuple[float, object]]] = []
    for t, rd in seq:
        if runs and runs[-1][-1][1].text == rd.text:
            runs[-1].append((t, rd))
        else:
            runs.append([(t, rd)])
    solid = [r for r in runs if len(r) >= 2] or runs
    first = solid[0][0][1].text
    final = solid[-1]
    value = final[0][1].text
    conf = sum(rd.conf for _, rd in final) / len(final)
    # Agreement is measured over the tail of the transition that the final run spans.
    tail = [rd for t, rd in seq if t >= final[0][0]]
    support = sum(1 for rd in tail if rd.text == value)
    return Vote(value, support, len(tail), conf), final[-1][0], first


def _save(path: Path, img: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)
    return str(path)


def read_transition(
    grabber: FrameGrabber,
    seg: Segment,
    fine_step: float,
    out_dir: Path,
    debug: bool,
    margin: float = 2.0,
) -> TransitionEvent:
    reads: list[ScreenRead] = []
    frames: dict[float, np.ndarray] = {}
    for i, (t, frame) in enumerate(grabber.frames(seg.start - margin, seg.end + margin, fine_step)):
        if classify(frame).screen != Screen.TRANSITION:
            continue
        names = ["blue_score", "red_score", "timer"]
        if len(reads) % 4 == 0:  # names/teams don't change; read a subset of frames
            names += ["match_name", "blue_team1", "blue_team2", "red_team1", "red_team2"]
        r = read_overlay(frame, t, names)
        reads.append(r)
        frames[t] = frame
        if debug:
            _save(out_dir / "debug" / f"transition_{fmt_time(seg.start)}" / f"{t:010.2f}.jpg",
                  annotate(frame, "overlay", r.as_dict(), fmt_time(t), r.blue_left))
    blue, t_b, first_b = last_stable(reads, "blue_score")
    red, t_r, first_r = last_stable(reads, "red_score")
    t_used = min(t for t in (t_b, t_r) if t is not None) if (t_b or t_r) else None
    ev = TransitionEvent(
        start=seg.start,
        end=seg.end,
        match=vote_match(reads),
        blue_auto=blue,
        red_auto=red,
        blue_teams=[vote(reads, "blue_team1"), vote(reads, "blue_team2")],
        red_teams=[vote(reads, "red_team1"), vote(reads, "red_team2")],
        t_used=t_used,
        first_blue=first_b,
        first_red=first_r,
        n_frames=len(reads),
        blue_left=side_vote(reads),
        timeline=[{"t": round(r.t, 2), **{k: r.text(k) for k in ("timer", "blue_score", "red_score")}}
                  for r in reads],
    )
    if t_used is not None:
        title = f"{ev.match} transition @ {fmt_time(t_used)}"
        rd = next(r for r in reads if r.t == t_used)
        ev.frame_path = _save(
            out_dir / "frames" / f"{safe_name(ev.match or 'unknown')}_{int(seg.start)}_transition.png",
            annotate(frames[t_used], "overlay", _evidence_values(ev, rd), title, rd.blue_left),
        )
    return ev


def _evidence_values(ev: TransitionEvent, rd: ScreenRead) -> dict[str, object]:
    """Labels for the saved transition frame: this frame's scores, voted teams/name."""
    teams = {f"{c}_team{i}": v.value for c in ("blue", "red")
             for i, v in enumerate(getattr(ev, f"{c}_teams"), 1)}
    return rd.as_dict() | teams | {"match_name": ev.match}


RESULT_DIGIT_FIELDS = (
    ["blue_final", "red_final", "blue_team1", "blue_team2", "red_team1", "red_team2"]
    + [f"{a}_{b}" for a in ("blue", "red") for b in BREAKDOWN]
)


def read_results_event(
    grabber: FrameGrabber,
    seg: Segment,
    n_samples: int,
    out_dir: Path,
    debug: bool,
) -> ResultsEvent:
    # Skip the very start/end of the run in case of fade animations.
    dur = seg.end - seg.start
    a, b = (seg.start + 0.15 * dur, seg.end - 0.1 * dur) if dur >= 3 else (seg.start, seg.end + 0.75)
    step = max(0.25, (b - a) / max(1, n_samples - 1))
    reads: list[ScreenRead] = []
    frames: dict[float, np.ndarray] = {}
    for t, frame in grabber.frames(a, b, step):
        if classify(frame).screen != Screen.RESULTS:
            continue
        r = read_results(frame, t)
        reads.append(r)
        frames[t] = frame
        if debug:
            _save(out_dir / "debug" / f"results_{fmt_time(seg.start)}" / f"{t:010.2f}.jpg",
                  annotate(frame, "results", r.as_dict(), fmt_time(t), r.blue_left))
    fields = {n: vote(reads, n) for n in RESULT_DIGIT_FIELDS}
    match = vote_match(reads)
    t_used = None
    if reads:
        # Representative frame: the one agreeing with the most voted values.
        best = max(reads, key=lambda r: sum(r.text(n) == fields[n].value for n in fields))
        t_used = best.t
        values = {n: v.value for n, v in fields.items()} | {"match_name": match}
        path = out_dir / "frames" / f"{safe_name(match or 'unknown')}_{int(seg.start)}_results.png"
        frame_path = _save(path, annotate(frames[t_used], "results", values,
                                          f"{match} results @ {fmt_time(t_used)}", best.blue_left))
    else:
        frame_path = None
    return ResultsEvent(seg.start, seg.end, match, fields, t_used, len(reads), side_vote(reads), frame_path)


def scan(
    video: Path,
    out_dir: Path,
    step: float = 1.0,
    fine_step: float = 0.25,
    start: float = 0.0,
    end: float | None = None,
    workers: int = 4,
    debug: bool = False,
    results_samples: int = 7,
    progress: Callable[[str], None] = log.info,
) -> tuple[list[TransitionEvent], list[ResultsEvent], list[tuple[float, Screen]]]:
    points = coarse_timeline(video, step, start, end, workers, out_dir / "timeline.json")
    trans_segs = segments(points, Screen.TRANSITION, max_gap=max(12.0, 2 * step))
    res_segs = segments(points, Screen.RESULTS, max_gap=max(6.0, 3 * step))
    progress(f"found {len(trans_segs)} transition and {len(res_segs)} results segments")
    transitions, results = [], []
    with FrameGrabber(video) as g:
        for i, s in enumerate(trans_segs, 1):
            ev = read_transition(g, s, fine_step, out_dir, debug)
            progress(f"[{i}/{len(trans_segs)}] transition {fmt_time(s.start)} {ev.match}: "
                     f"blue {ev.blue_auto.value} red {ev.red_auto.value}")
            transitions.append(ev)
        for i, s in enumerate(res_segs, 1):
            ev = read_results_event(g, s, results_samples, out_dir, debug)
            progress(f"[{i}/{len(res_segs)}] results {fmt_time(s.start)} {ev.match}: "
                     f"blue {ev.fields['blue_final'].value} red {ev.fields['red_final'].value}")
            results.append(ev)
    (out_dir / "events.json").write_text(json.dumps(
        {"transitions": [asdict(e) for e in transitions], "results": [asdict(e) for e in results]},
        indent=1, ensure_ascii=False))
    return transitions, results, points
