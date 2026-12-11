"""Crossing analysis: synthetic paths with hand-computed answers + Villahermosa regression."""
import copy
import json
import pathlib

import numpy as np
import pytest

from src.crossings import find_crossings, piece_intersections

DT = 1 / 30


def seg(tid, t, x, y, n=0):
    return {"track_id": tid, "segment_id": f"{tid}.{n}", "category": "vehicle",
            "t": list(map(float, t)), "x": list(map(float, x)), "y": list(map(float, y)),
            "quality": {"moving": True}}


def line(tid, t0, t1, p0, vel, n=0):
    t = np.arange(t0, t1 + 1e-9, DT)
    return seg(tid, t, p0[0] + vel[0] * (t - t0), p0[1] + vel[1] * (t - t0), n)


A_EAST = line(1, 0, 10, (0, 0), (1, 0))                  # reaches x=5 at t=5


def test_perpendicular_crossing():
    B = line(2, 2, 12, (5, -5), (0, 1))                  # reaches y=0 at t = 2 + 5 = 7
    (e,) = find_crossings([A_EAST, B])["events"]
    assert e["point_nu"] == pytest.approx([5, 0], abs=1e-6)
    assert (e["t_a"], e["t_b"], e["gap_s"]) == pytest.approx((5, 7, 2), abs=1e-6)
    assert e["angle_deg"] == pytest.approx(90) and e["first"] == "a"


def test_45_degree_crossing():
    B = line(2, 0, 8, (2, -3), (1, 1))                   # y=0 at t=3, x=5 there
    (e,) = find_crossings([A_EAST, B])["events"]
    assert (e["t_a"], e["t_b"], e["gap_s"]) == pytest.approx((5, 3, 2), abs=1e-6)
    assert e["angle_deg"] == pytest.approx(45, abs=0.1) and e["first"] == "b"


def test_multiple_crossings_of_one_pair_are_all_reported():
    t = np.arange(0, 4 * np.pi, DT)
    A = seg(1, t, t, np.sin(t))                          # crosses y=0 at x = k*pi, time k*pi
    B = line(2, 0, 15, (-1, 0), (1, 0))                  # at x = k*pi at time k*pi + 1
    ev = sorted(find_crossings([A, B])["events"], key=lambda e: e["t_a"])
    # x = 0 and x = 4*pi are at A's ends -> excluded; pi, 2pi, 3pi remain
    assert [e["t_a"] for e in ev] == pytest.approx([np.pi, 2 * np.pi, 3 * np.pi], abs=2e-3)
    assert all(e["gap_s"] == pytest.approx(1, abs=2e-3) for e in ev)
    # heading over +-0.5 s: dx = 1, |dy| = 2 sin(0.5) -> atan(0.9589) = 43.8 deg
    assert all(e["angle_deg"] == pytest.approx(np.degrees(np.arctan(2 * np.sin(0.5))), abs=0.2) for e in ev)


def test_parallel_and_collinear_paths_give_no_events():
    par = line(2, 0, 10, (0, 1), (1, 0))
    res = find_crossings([A_EAST, par])
    assert res["events"] == [] and res["diagnostics"]["raw_points"] == 0
    same_lane = line(2, 3, 13, (0, 0), (1, 0))           # follows A in the same lane
    res = find_crossings([A_EAST, same_lane])
    assert res["events"] == [] and res["diagnostics"]["overlaps"] > 0


def test_touching_at_endpoint_is_excluded():
    B = line(2, 0, 5, (5, -5), (0, 1))                   # ends exactly on A's path
    res = find_crossings([A_EAST, B])
    assert res["events"] == []


def test_same_track_segments_never_cross_each_other():
    B = line(1, 2, 12, (5, -5), (0, 1), n=1)             # same track_id, other segment
    assert find_crossings([A_EAST, B])["events"] == []


def test_low_angle_filtered():
    v = (np.cos(np.radians(10)), np.sin(np.radians(10)))
    B = line(2, 0, 10, (5 - 5 * v[0], -5 * v[1]), v)     # crosses A at (5,0) at 10 deg
    assert find_crossings([A_EAST, B])["events"] == []
    assert find_crossings([A_EAST, B], {"min_angle_deg": 5})["events"][0]["angle_deg"] == pytest.approx(10, abs=0.1)


def test_jitter_triple_crossing_is_deduplicated():
    ys = list(np.linspace(-5, -0.02, 150)) + [0.01, -0.01, 0.02] + list(np.linspace(0.05, 5, 150))
    xs = [5 + 0.005 * k for k in range(len(ys))]
    t = 2 + DT * np.arange(len(ys))
    (e,) = find_crossings([A_EAST, seg(2, t, xs, ys)])["events"]
    assert e["n_merged"] == 3 and e["angle_deg"] > 80


def test_inputs_not_modified():
    B = line(2, 2, 12, (5, -5), (0, 1)); segs = [A_EAST, B]; before = copy.deepcopy(segs)
    find_crossings(segs)
    assert segs == before


def test_piece_intersection_formula():
    i, u, j, v, n_ov = piece_intersections(np.array([[0, 0], [4, 0.0]]), np.array([[1, -1], [1, 3.0]]))
    assert list(i) == [0] and list(j) == [0] and u[0] == pytest.approx(0.25) and v[0] == pytest.approx(0.25)


# ---- regression: manually reviewed Villahermosa candidates -------------------------------
FIX = pathlib.Path(__file__).parent / "fixtures" / "villahermosa_focus_segments.json"
# Values from Phase 1 (phase1_crossing_check.py: an independent implementation using Shapely
# intersection + arc-length projection), centre contact point, f = 1070 px, smoothed paths.
EXPECTED = {("12.0", "66.0"): (5.516, 55.3), ("12.0", "586.2"): (2.487, 48.9), ("12.0", "64.0"): (4.191, 41.9)}


def test_villahermosa_reviewed_events_regression():
    segs = json.loads(FIX.read_text())["segments"]
    ev = {(e["segment_a"], e["segment_b"]): e for e in find_crossings(segs)["events"]}
    for pair, (gap, ang) in EXPECTED.items():
        assert pair in ev, pair
        assert ev[pair]["gap_s"] == pytest.approx(gap, abs=0.02)
        assert ev[pair]["angle_deg"] == pytest.approx(ang, abs=1.0)
