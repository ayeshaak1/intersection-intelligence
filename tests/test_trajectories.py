"""Trajectory cleaning tests on a synthetic raw tracking result (identity registration)."""
import numpy as np
import pytest

from src.trajectories import build_trajectories, interpolate_gap, savgol_smooth

FPS, N = 30.0, 120
PARAMS = {"max_interp_gap_frames": 5, "smoothing_window": 7, "min_duration_s": 1.0,
          "edge_margin_px": 4, "moving_min_displacement_plane": 0.15}


def scene(tracks, failed_frames=()):
    """tracks: {tid: {frame: (cx, cy)}} -> raw/reg/cal dicts. 20x20 px boxes, class car."""
    rows = [[] for _ in range(N)]
    for tid, obs in tracks.items():
        for f, (cx, cy) in obs.items():
            rows[f].append([tid, 2, 0.6, cx - 10, cy - 10, cx + 10, cy + 10, 0])
    raw = {"meta": {"width": 1000, "height": 1000, "fps": FPS},
           "frames": [{"frame": f, "t_frame": f / FPS, "t_pts": f / FPS} for f in range(N)], "tracks": rows}
    reg = {"frames": [{"frame": f, "status": "failed" if f in failed_frames else "ok",
                       "H_reg": None if f in failed_frames else np.eye(3).tolist()} for f in range(N)]}
    cal = {"H_cal": np.diag([0.01, 0.01, 1.0]).tolist(), "contact_point": "center",
           "roi_polygon_px": [[0, 0], [999, 0], [999, 999], [0, 999]],
           "exclusion_polygons_px": {"hole": [[600, 0], [700, 0], [700, 999], [600, 999]]}}
    return raw, reg, cal


def line_track(frames, x0=100, vx=3.0, y=500):
    return {f: (x0 + vx * f, y) for f in frames}


def run(tracks, failed=()):
    raw, reg, cal = scene(tracks, failed)
    return build_trajectories(raw, reg, cal, PARAMS, {"2": "car"})


def segs_of(clean, tid):
    return [s for s in clean["segments"] if s["track_id"] == tid]


def test_savgol_preserves_lines_and_quadratics():
    t = np.arange(30, dtype=float)
    for xy in (np.c_[2 * t + 1, -t], np.c_[0.1 * t ** 2, t ** 2 - 3 * t]):
        assert np.allclose(savgol_smooth(xy, 7, 2), xy, atol=1e-9)     # incl. edges


def test_savgol_reduces_noise_and_short_input_unchanged():
    rng = np.random.default_rng(0); t = np.arange(200.0)
    clean = np.c_[t, 0.5 * t]; noisy = clean + rng.normal(0, 1, clean.shape)
    assert np.abs(savgol_smooth(noisy) - clean).mean() < np.abs(noisy - clean).mean()
    short = np.array([[0, 0], [1, 1.0]])
    assert np.array_equal(savgol_smooth(short), short)


def test_interpolate_gap_is_linear_and_exclusive():
    out = interpolate_gap(10, 14, (0, 0), (4, 8), 1.0, 1.4)
    assert [r[0] for r in out] == [11, 12, 13]
    assert np.allclose([r[1:] for r in out], [[1.1, 1, 2], [1.2, 2, 4], [1.3, 3, 6]])


def test_short_gap_is_interpolated_and_flagged():
    frames = [f for f in range(0, 60) if f not in (20, 21, 22)]
    _, clean, _ = run({1: line_track(frames)})
    (s,) = segs_of(clean, 1)
    assert s["frame"] == list(range(0, 60))
    flagged = [f for f, i in zip(s["frame"], s["interpolated"]) if i]
    assert flagged == [20, 21, 22]
    assert all(c is None for c, i in zip(s["conf"], s["interpolated"]) if i)
    assert s["quality"]["n_interpolated"] == 3


def test_long_gap_splits_without_artificial_segment():
    frames = list(range(0, 40)) + list(range(50, 100))              # 9-frame gap > 5
    _, clean, _ = run({1: line_track(frames, vx=1.0)})
    ss = segs_of(clean, 1)
    assert len(ss) == 2 and ss[0]["frame"][-1] == 39 and ss[1]["frame"][0] == 50
    assert not any(any(s["interpolated"]) for s in ss)


def test_registration_failure_splits_even_for_short_gap():
    frames = [f for f in range(0, 90) if f not in (45, 46)]          # 2-frame gap would be bridged ...
    _, clean, _ = run({1: line_track(frames, vx=1.0)}, failed={46})  # ... but registration failed inside it
    ss = segs_of(clean, 1)
    assert len(ss) == 2 and ss[0]["frame"][-1] == 44 and ss[1]["frame"][0] == 47


def test_observed_frame_with_failed_registration_is_invalid():
    traj_raw, clean, rep = run({1: line_track(range(0, 90), vx=1.0)}, failed={60})
    assert traj_raw["tracks"][0]["valid"][60] is False
    assert [s["frame"][-1] for s in segs_of(clean, 1)][0] == 59
    assert rep["summary"]["invalid_registration"] == 1


def test_exclusion_zone_splits_track():
    # x = 100 + 5f: x = 600 at f = 100 lies ON the band's boundary (not strictly inside -> valid);
    # frames 101..119 are inside the excluded band 600..700 -> the segment ends at 100
    _, clean, _ = run({1: line_track(range(0, N), vx=5.0)})
    ss = segs_of(clean, 1)
    assert all(not (6.0 < x < 7.0) for s in ss for x in s["x_unsmoothed"])
    assert ss[0]["frame"][-1] == 100


def test_short_segments_dropped_and_no_stale_samples():
    _, clean, rep = run({1: line_track(range(10, 25)), 2: line_track(range(30, 80), y=200)})
    assert segs_of(clean, 1) == [] and rep["summary"]["segments_dropped_short"] == 1
    (s,) = segs_of(clean, 2)
    assert s["frame"][0] == 30 and s["frame"][-1] == 79               # nothing before start / after end
    assert s["t"][0] == pytest.approx(30 / FPS, abs=1e-4)


def test_edge_clipped_boxes_invalid():
    obs = {f: (5.0 + 0 * f, 500) for f in range(0, 40)}                # box touches left image edge
    traj_raw, clean, _ = run({1: obs})
    assert not any(traj_raw["tracks"][0]["valid"]) and segs_of(clean, 1) == []


def test_smoothing_shift_is_small_on_jittery_line():
    rng = np.random.default_rng(3)
    obs = {f: (100 + 2.0 * f + rng.normal(0, 0.5), 500 + rng.normal(0, 0.5)) for f in range(0, 90)}
    _, clean, _ = run({1: obs})
    (s,) = segs_of(clean, 1)
    assert s["quality"]["smoothing_max_shift_nu"] < 0.02                # < 2 px at 0.01 nu/px


def test_different_ids_are_never_joined():
    # vehicle lost as id 1 at frame 39 and re-detected as id 2 at frame 41, same place:
    # no identity stitching -> two independent segments, nothing interpolated between them
    _, clean, _ = run({1: line_track(range(0, 40), vx=1.0), 2: line_track(range(41, 90), vx=1.0)})
    (s1,), (s2,) = segs_of(clean, 1), segs_of(clean, 2)
    assert s1["frame"][-1] == 39 and s2["frame"][0] == 41
    assert not any(s1["interpolated"]) and not any(s2["interpolated"])
