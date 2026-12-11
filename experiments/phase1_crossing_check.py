"""Phase 1 check: are the two preliminary crossing events preserved after registration,
calibration and cleaning? (Formal crossing analysis is Phase 2; this is a verification.)

Differences from the Phase 0B image-space screen:
  * road-plane coordinates (normalized, not metric);
  * ALL intersection points of each pair are evaluated (no pts[0]); near-duplicates
    (within DEDUP_NU and DEDUP_S) are merged;
  * headings measured in the plane over +/- HEADING_WINDOW_S;
  * repeated for contact point (bottom_center | center), smoothed vs unsmoothed paths and
    the focal-length sensitivity calibrations.
Thresholds are heuristics (see docs/LEARNING.md), kept configurable here.

Usage: .venv/Scripts/python.exe experiments/phase1_crossing_check.py configs/villahermosa.json
"""
import copy
import itertools
import json
import sys
import pathlib

import numpy as np
from shapely.geometry import LineString, Point

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.config import load_config, read_json, write_json
from src.trajectories import build_trajectories

MIN_ANGLE_DEG = 30.0
ENDPOINT_EXCLUDE_S = 0.5
HEADING_WINDOW_S = 0.5
DEDUP_NU, DEDUP_S = 0.05, 0.5
MAX_GAP_S = 30.0
FOCUS = {(12, 586), (12, 66), (12, 64)}   # Phase 0B pairs: 12x2108 -> 586, 12x861 -> 66, 12x64


def arrival(seg_xy, seg_t, p):
    line = LineString(seg_xy)
    s = line.project(Point(p))
    cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(seg_xy, axis=0), axis=1))]
    return float(np.interp(s, cum, seg_t)), s, cum[-1]


def heading(xy, t, tq):
    i0 = int(np.searchsorted(t, tq - HEADING_WINDOW_S)); i1 = int(min(np.searchsorted(t, tq + HEADING_WINDOW_S), len(t) - 1))
    d = xy[i1] - xy[i0]; n = np.linalg.norm(d)
    return d / n if n > 1e-9 else None


def crossings(segments, smoothed=True):
    segs = [s for s in segments if s["quality"]["moving"]]
    out = []
    for A, B in itertools.combinations(segs, 2):
        if A["track_id"] == B["track_id"]:
            continue
        ka, kb = ("x", "y") if smoothed else ("x_unsmoothed", "y_unsmoothed")
        xa = np.c_[A[ka], A[kb]]; xb = np.c_[B[ka], B[kb]]
        ta = np.array(A["t"]); tb = np.array(B["t"])
        inter = LineString(xa).intersection(LineString(xb))
        if inter.is_empty:
            continue
        geoms = getattr(inter, "geoms", [inter])
        pts = [g for g in geoms if g.geom_type == "Point"]
        n_overlap = sum(g.geom_type != "Point" for g in geoms)
        cand = []
        for p in pts:
            t1, s1, L1 = arrival(xa, ta, (p.x, p.y)); t2, s2, L2 = arrival(xb, tb, (p.x, p.y))
            if min(t1 - ta[0], ta[-1] - t1, t2 - tb[0], tb[-1] - t2) < ENDPOINT_EXCLUDE_S:
                continue
            h1, h2 = heading(xa, ta, t1), heading(xb, tb, t2)
            if h1 is None or h2 is None:
                continue
            ang = float(np.degrees(np.arccos(np.clip(abs(h1 @ h2), 0, 1))))
            cand.append({"p": [p.x, p.y], "t_a": t1, "t_b": t2, "gap": abs(t1 - t2), "angle": ang})
        # merge near-duplicates (same physical crossing found several times by jittery paths)
        merged = []
        for c in sorted(cand, key=lambda c: c["t_a"]):
            if merged and np.hypot(c["p"][0] - merged[-1]["p"][0], c["p"][1] - merged[-1]["p"][1]) < DEDUP_NU \
                    and abs(c["t_a"] - merged[-1]["t_a"]) < DEDUP_S:
                merged[-1]["n_merged"] += 1; continue
            merged.append({**c, "n_merged": 1})
        for c in merged:
            if c["angle"] >= MIN_ANGLE_DEG and c["gap"] <= MAX_GAP_S:
                out.append({"a": A["segment_id"], "b": B["segment_id"], "ta_id": A["track_id"], "tb_id": B["track_id"],
                            "point_nu": [round(v, 4) for v in c["p"]], "t_a": round(c["t_a"], 3), "t_b": round(c["t_b"], 3),
                            "gap_s": round(c["gap"], 3), "angle_deg": round(c["angle"], 1),
                            "n_points_in_pair": len(pts), "n_merged": c["n_merged"], "overlaps": n_overlap})
    return out


cfg = load_config(sys.argv[1])
raw = read_json(cfg["_out"] / "raw_tracking.json"); reg = read_json(cfg["_out"] / "registration.json")
cal0 = read_json(cfg["_out"] / "calibration.json")
cases = []
for cp in ("center", "bottom_center"):
    for fkey in ["nominal"] + list(cal0.get("H_cal_sensitivity", {})):
        cal = copy.deepcopy(cal0); cal["contact_point"] = cp
        if fkey != "nominal":
            cal["H_cal"] = cal0["H_cal_sensitivity"][fkey]
        _, clean, _ = build_trajectories(raw, reg, cal, cfg["trajectories"], cfg["detection"]["classes"])
        for smoothed in (True, False):
            ev = crossings(clean["segments"], smoothed)
            focus = [e for e in ev if (min(e["ta_id"], e["tb_id"]), max(e["ta_id"], e["tb_id"])) in FOCUS]
            cases.append({"contact_point": cp, "focal": fkey, "smoothed": smoothed, "n_events": len(ev), "focus": focus,
                          "all_events": ev if (cp == cfg["calibration"]["contact_point"] and fkey == "nominal" and smoothed) else None})
            print(f"{cp:13s} f={fkey:7s} smoothed={smoothed!s:5s} events(angle>={MIN_ANGLE_DEG:.0f}deg)={len(ev):3d} focus:",
                  [(e["a"], e["b"], e["t_a"], e["t_b"], e["gap_s"], e["angle_deg"]) for e in focus])
write_json(cfg["_out"] / "phase1_crossing_check.json", cases, indent=1)
