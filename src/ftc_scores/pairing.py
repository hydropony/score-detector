"""Pair transition and results events into one row per match, with flags."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .layout import BREAKDOWN
from .scan import ResultsEvent, TransitionEvent, Vote
from .video import fmt_time

# How far apart a nameless event may be from a named one to inherit its name.
NAME_INHERIT_WINDOW = 8 * 60

FLAG_BREAKDOWN = "breakdown_mismatch"
FLAG_AUTO_GT_FINAL = "auto_gt_final"
FLAG_LOW_CONF = "low_ocr_confidence"
FLAG_NO_TRANSITION = "no_transition"
FLAG_NO_RESULTS = "no_results"
FLAG_REPLAYED = "replayed"
FLAG_RESULTS_DIFFER = "results_shown_twice_differ"
FLAG_TEAMS = "teams_mismatch"
FLAG_AUTO_CHANGED = "auto_changed_during_transition"  # informational


@dataclass
class Row:
    match: str
    sort_key: tuple
    transition: TransitionEvent | None = None
    results: ResultsEvent | None = None
    flags: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_record(self) -> dict[str, object]:
        t, r = self.transition, self.results
        rec: dict[str, object] = {"match": self.match}
        rec["blue_teams"] = _teams(t.blue_teams if t else None, r, "blue")
        rec["red_teams"] = _teams(t.red_teams if t else None, r, "red")
        rec["blue_auto"] = t.blue_auto.int_value if t else None
        rec["red_auto"] = t.red_auto.int_value if t else None
        rec["blue_final"] = r.fields["blue_final"].int_value if r else None
        rec["red_final"] = r.fields["red_final"].int_value if r else None
        for side in ("blue", "red"):
            a, f = rec[f"{side}_auto"], rec[f"{side}_final"]
            rec[f"{side}_teleop"] = f - a if a is not None and f is not None else None
        for side in ("blue", "red"):
            for b in BREAKDOWN:
                rec[f"{side}_{b}"] = r.fields[f"{side}_{b}"].int_value if r else None
        rec["transition_time"] = fmt_time(t.t_used) if t and t.t_used is not None else ""
        rec["results_time"] = fmt_time(r.t_used) if r and r.t_used is not None else ""
        rec["auto_first_seen"] = f"{t.first_blue}/{t.first_red}" if t else ""
        rec["overlay_blue_side"] = _side(t.blue_left) if t else ""
        rec["results_blue_side"] = _side(r.blue_left) if r else ""
        rec["flags"] = ";".join(self.flags)
        rec["notes"] = "; ".join(self.notes)
        rec["transition_frame"] = t.frame_path if t else ""
        rec["results_frame"] = r.frame_path if r else ""
        return rec


def _side(blue_left: bool | None) -> str:
    return {True: "left", False: "right", None: "unknown"}[blue_left]


def _teams(tv: list[Vote] | None, r: ResultsEvent | None, side: str) -> str:
    if tv and all(v.value for v in tv):
        return " ".join(v.value for v in tv)  # type: ignore[misc]
    if r:
        vals = [r.fields[f"{side}_team{i}"].value for i in (1, 2)]
        return " ".join(v for v in vals if v)
    return ""


_QUAL = re.compile(r"Qualification (\d+) of (\d+)")


def sort_key(name: str, first_time: float) -> tuple:
    m = _QUAL.fullmatch(name)
    if m:
        return (0, int(m.group(1)), first_time)
    return (1, first_time, 0)


def _inherit_names(trans: list[TransitionEvent], res: list[ResultsEvent]) -> None:
    """Give nameless events the name of the matching neighbour in time."""
    for r in res:
        if r.match is None:
            prior = [t for t in trans if t.match and 0 < r.start - t.end < NAME_INHERIT_WINDOW]
            if prior:
                r.match = prior[-1].match
    for t in trans:
        if t.match is None:
            after = [r for r in res if r.match and 0 < r.start - t.end < NAME_INHERIT_WINDOW]
            if after:
                t.match = after[0].match


def pair(
    transitions: list[TransitionEvent], results: list[ResultsEvent]
) -> tuple[list[Row], list[str]]:
    """Return (rows, report lines)."""
    transitions = sorted(transitions, key=lambda e: e.start)
    results = sorted(results, key=lambda e: e.start)
    _inherit_names(transitions, results)
    report: list[str] = []

    for e in transitions:
        if e.match is None:
            report.append(f"transition at {fmt_time(e.start)} has no readable match name; skipped")
    for e in results:
        if e.match is None:
            report.append(f"results screen at {fmt_time(e.start)} has no readable match name; skipped")

    names = {e.match for e in [*transitions, *results] if e.match}
    rows: list[Row] = []
    for name in names:
        ts = [e for e in transitions if e.match == name]
        rs = [e for e in results if e.match == name]
        first = min(e.start for e in [*ts, *rs])
        row = Row(name, sort_key(name, first))

        if rs:
            row.results = rs[-1]
            if len(rs) > 1:
                finals = {(r.fields["blue_final"].value, r.fields["red_final"].value) for r in rs}
                times = ", ".join(fmt_time(r.start) for r in rs)
                if len(finals) > 1:
                    row.flags.append(FLAG_RESULTS_DIFFER)
                    row.notes.append(f"results shown {len(rs)}x with different scores ({times}); used last")
                else:
                    row.notes.append(f"results shown {len(rs)}x ({times})")
        else:
            row.flags.append(FLAG_NO_RESULTS)

        if ts:
            # Use the last transition before the results used (a replay's results
            # come after the replay's transition); otherwise the last one seen.
            anchor = row.results.start if row.results else float("inf")
            before = [t for t in ts if t.start < anchor]
            row.transition = before[-1] if before else ts[-1]
            if len(ts) > 1:
                row.flags.append(FLAG_REPLAYED)
                row.notes.append("transition seen at " + ", ".join(fmt_time(t.start) for t in ts)
                                 + f"; used {fmt_time(row.transition.start)}")
            if not before and row.results:
                row.notes.append("transition used comes after the results screen")
        else:
            row.flags.append(FLAG_NO_TRANSITION)

        _check(row)
        rows.append(row)

    rows.sort(key=lambda r: r.sort_key)
    report += _gaps(rows)
    return rows, report


def _check(row: Row) -> None:
    t, r = row.transition, row.results
    votes: list[Vote] = []
    if t:
        votes += [t.blue_auto, t.red_auto]
        if t.changed:
            row.flags.append(FLAG_AUTO_CHANGED)
            row.notes.append(f"auto went {t.first_blue}/{t.first_red} -> "
                             f"{t.blue_auto.value}/{t.red_auto.value} during transition")
    if r:
        votes += list(r.fields.values())
        for side in ("blue", "red"):
            final = r.fields[f"{side}_final"].int_value
            parts = [r.fields[f"{side}_{b}"].int_value for b in BREAKDOWN]
            if final is None or any(p is None for p in parts) or sum(parts) != final:  # type: ignore[arg-type]
                row.flags.append(FLAG_BREAKDOWN)
                row.notes.append(f"{side}: breakdown {parts} vs final {final}")
                break
    if t and r:
        for side in ("blue", "red"):
            a = getattr(t, f"{side}_auto").int_value
            f = r.fields[f"{side}_final"].int_value
            if a is not None and f is not None and a > f:
                row.flags.append(FLAG_AUTO_GT_FINAL)
                break
        ot = sorted(v.value or "" for v in [*t.blue_teams, *t.red_teams])
        rt = sorted(r.fields[f"{s}_team{i}"].value or "" for s in ("blue", "red") for i in (1, 2))
        if ot != rt:
            row.flags.append(FLAG_TEAMS)
            row.notes.append(f"teams overlay {ot} vs results {rt}")
    for ev, label in ((t, "overlay"), (r, "results")):
        if ev and ev.blue_left is None:
            votes.append(Vote(None, 0, 0, 0.0))
            row.notes.append(f"{label}: could not tell which side is blue (assumed left)")
    if any(v.low for v in votes):
        row.flags.append(FLAG_LOW_CONF)
        low = []
        if t:
            low += [n for n, v in (("blue_auto", t.blue_auto), ("red_auto", t.red_auto)) if v.low]
        if r:
            low += [n for n, v in r.fields.items() if v.low]
        row.notes.append("low confidence: " + ", ".join(low))


def _gaps(rows: list[Row]) -> list[str]:
    out = []
    totals = set()
    seen = set()
    for row in rows:
        m = _QUAL.fullmatch(row.match)
        if m:
            seen.add(int(m.group(1)))
            totals.add(int(m.group(2)))
    if len(totals) > 1:
        out.append(f"inconsistent qualification totals read: {sorted(totals)}")
    if totals:
        expected = set(range(1, max(totals) + 1))
        missing = sorted(expected - seen)
        if missing:
            out.append("qualification matches not found at all: " + ", ".join(map(str, missing)))
    for row in rows:
        if FLAG_NO_TRANSITION in row.flags:
            out.append(f"{row.match}: no transition screen found")
        if FLAG_NO_RESULTS in row.flags:
            out.append(f"{row.match}: no results screen found")
    return out
