"""Ground truth from the spec (Qualification 19) plus a red-left overlay frame."""

from pathlib import Path

import cv2
import pytest

from ftc_scores.detect import Screen, classify
from ftc_scores.ocr import Read
from ftc_scores.readers import ScreenRead, read_overlay, read_results
from ftc_scores.scan import last_stable

FIX = Path(__file__).parent / "fixtures"


def load(name):
    img = cv2.imread(str(FIX / name))
    assert img is not None, name
    return img


@pytest.mark.parametrize(
    "name,screen",
    [
        ("q19_transition_0-08.png", Screen.TRANSITION),
        ("q19_transition_0-01.png", Screen.TRANSITION),
        ("q19_teleop.png", Screen.TELEOP),
        ("q19_results.png", Screen.RESULTS),
        ("q11_red_left.png", Screen.OVERLAY_OTHER),  # pre-start, no timer icon
    ],
)
def test_classify(name, screen):
    assert classify(load(name)).screen == screen


def test_q19_transition():
    early = read_overlay(load("q19_transition_0-08.png"), 0)
    late = read_overlay(load("q19_transition_0-01.png"), 0)
    assert early.match == late.match == "Qualification 19 of 23"
    assert early.blue_left and late.blue_left
    assert (early.value("blue_score"), early.value("red_score")) == (13, 16)
    # Referees corrected red during the transition; the late value is the auto score.
    assert (late.value("blue_score"), late.value("red_score")) == (13, 13)
    assert [late.text("blue_team1"), late.text("blue_team2")] == ["18742", "11044"]
    assert [late.text("red_team1"), late.text("red_team2")] == ["33689", "33333"]


def test_q19_results():
    r = read_results(load("q19_results.png"), 0)
    assert r.match == "Qualification 19 of 23"
    assert r.blue_left
    expected = {
        "blue_final": 95, "red_final": 69,
        "blue_leave_park": 23, "blue_hive": 72, "blue_flower": 0, "blue_garden": 0, "blue_foul": 0,
        "red_leave_park": 23, "red_hive": 44, "red_flower": 0, "red_garden": 2, "red_foul": 0,
        "blue_team1": 18742, "blue_team2": 11044, "red_team1": 33689, "red_team2": 33333,
    }
    assert {k: r.value(k) for k in expected} == expected


def test_red_left_overlay():
    r = read_overlay(load("q11_red_left.png"), 0)
    assert r.blue_left is False
    assert r.match == "Qualification 11 of 23"
    assert [r.text("red_team1"), r.text("red_team2")] == ["9746", "38809"]
    assert [r.text("blue_team1"), r.text("blue_team2")] == ["18742", "33689"]


def _seq(values):
    return [ScreenRead(i * 0.25, {"s": Read(v, 95.0)}) for i, v in enumerate(values)]


def test_last_stable_takes_final_run_and_ignores_glitches():
    vote, t, first = last_stable(_seq(["16", "16", "16", "18", "13", "13", "13", "1"]), "s")
    assert (vote.value, first) == ("13", "16")
    assert t == 6 * 0.25


def test_segments_bridge_stinger_but_not_teleop():
    from ftc_scores.scan import segments

    T, O, A, P = Screen.TRANSITION, Screen.OTHER, Screen.AUTO, Screen.TELEOP
    pts = list(enumerate([A, T, T, O, O, T, T, P, P, A, T, T, P]))
    segs = segments([(float(t), s) for t, s in pts], T, max_gap=12)
    assert [(s.start, s.end) for s in segs] == [(1, 6), (10, 11)]
