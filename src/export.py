"""Export the versioned scene data contract (scene.json) for the frontend.  [Ours]

See docs/DATA_CONTRACT.md for field definitions. Units are consistent throughout:
time in seconds (container presentation timestamps), image/reference coordinates in pixels,
road-plane coordinates in normalized units (nu, not metric).
"""
from __future__ import annotations

import datetime as dt
import pathlib

import numpy as np

from . import SCHEMA_VERSION
from .config import PROJECT_ROOT, read_json, write_json
from .geometry import apply_homography


def _flat(H):
    return None if H is None else [round(float(v), 9) for v in np.asarray(H).ravel()]


def export_scene(cfg: dict) -> pathlib.Path:
    o = cfg["_out"]
    raw = read_json(o / "raw_tracking.json")
    reg = read_json(o / "registration.json")
    cal = read_json(o / "calibration.json")
    clean = read_json(o / "trajectories_clean.json")["segments"]
    rep = read_json(o / "trajectories_report.json")
    review_path = PROJECT_ROOT / "configs" / f"{cfg['name']}_review.json"
    review = read_json(review_path)["tracks"] if review_path.exists() else {}

    H_cal = np.array(cal["H_cal"])
    excl = cal["exclusion_polygons_px"]
    roi_nu = apply_homography(H_cal, np.array(cal["roi_polygon_px"], float))[0]
    excl_nu = {}
    for name, poly in excl.items():
        p, ok = apply_homography(H_cal, np.array(poly, float))
        excl_nu[name] = np.round(p[ok], 4).tolist()
    xs = np.concatenate([s["x"] for s in clean]); ys = np.concatenate([s["y"] for s in clean])
    meta = raw["meta"]
    frames = raw["frames"]
    scene = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "generator": "intersection-intelligence src.process_video",
        "source": {"source_type": "observed", **cfg["source"]},
        "video": {"file": pathlib.Path(cfg["video"]).name, "width": meta["width"], "height": meta["height"],
                  "fps": meta["fps"], "frame_count": meta["frames_decoded"],
                  "duration_s": round(frames[-1]["t_pts"] + 1 / meta["fps"], 4),
                  "time_base": "container presentation timestamp (s) of each decoded frame",
                  "frame_times_s": [round(f["t_pts"], 4) for f in frames]},
        "coordinate_systems": {
            "image": {"units": "px", "origin": "top-left", "y_axis": "down", "note": "pixels of the decoded frame t"},
            "reference": {"units": "px", "frame_index": reg["reference_frame"],
                          "note": "pixels of the reference frame; p_ref ~ H_reg[t] p_image"},
            "road_plane": {"units": "nu", "metric": False, "y_axis": "down (screen convention)",
                           "definition": cal.get("reference_points_note", ""),
                           "note": "p_plane ~ H_cal p_ref; shape assumes the stated camera model; not metres"}},
        "registration": {"method": "ORB features + Lowe ratio test + RANSAC homography to the reference frame; detected road users masked",
                         "summary": reg["summary"],
                         "frame_status_counts": {k: sum(f["status"] == k for f in reg["frames"]) for k in ("reference", "ok", "failed")},
                         "note": "frame 0 is the reference (identity by definition). failed frames have H_reg = null: "
                                 "no road-plane data exists for them and trajectories are split there.",
                         "frames": [{"frame": f["frame"], "status": f["status"], "reason": f["reason"], "H_reg": _flat(f["H_reg"]),
                                     "n_inliers": f["n_inliers"], "inlier_ratio": None if f["inlier_ratio"] is None else round(f["inlier_ratio"], 3),
                                     "residual_px_median": None if f["residual_px_median"] is None else round(f["residual_px_median"], 3)}
                                    for f in reg["frames"]]},
        "calibration": {"method": cal["method"], "status": "approximate_normalized_not_metric",
                        "H_cal": _flat(cal["H_cal"]), "H_cal_inv": _flat(cal["H_cal_inv"]),
                        "assumption": cal["assumption"], "contact_point": cal["contact_point"],
                        "units": "nu (normalized road-plane unit); NOT metres. No speeds or distances in physical units are derivable.",
                        "uncertainty": {"focal_px_assumed": cal.get("focal_px"),
                                        "focal_px_sensitivity_range": list(cal.get("H_cal_sensitivity", {}).keys()),
                                        "paseo_tabasco_parallel_lines": cal["validation"].get("paseo_tabasco_parallel"),
                                        "contact_point_offset_nu_p50": 0.087,
                                        "note": "shape accurate to a few degrees under the stated assumptions; see docs/LEARNING.md 1.5-1.6"},
                        "validation": cal["validation"], "focal_px": cal.get("focal_px"),
                        "roi_polygon_px": cal["roi_polygon_px"], "exclusion_polygons_px": excl,
                        "roi_polygon_nu": np.round(roi_nu, 4).tolist(), "exclusion_polygons_nu": excl_nu,
                        "view_bounds_nu": [round(float(xs.min()), 3), round(float(ys.min()), 3),
                                           round(float(xs.max()), 3), round(float(ys.max()), 3)]},
        "tracks": [],
        "events": [],
        "events_note": "Crossing events are produced in Phase 2.",
        "pipeline": {"detection": cfg["detection"], "tracking": cfg["tracking"], "trajectories": cfg["trajectories"],
                     "trajectory_summary": rep["summary"]},
    }
    for s in clean:
        r = review.get(str(s["track_id"]), {"status": "unreviewed", "notes": ""})
        scene["tracks"].append({
            "track_id": s["track_id"], "segment_id": s["segment_id"], "category": s["category"],
            "class_majority": s["class_majority"], "class_counts": s["class_counts"],
            "samples": {"frame": s["frame"], "t": s["t"], "x": s["x"], "y": s["y"],
                        "interpolated": s["interpolated"], "conf": s["conf"]},
            "t_start": s["t"][0], "t_end": s["t"][-1],
            "quality": s["quality"], "review": {"status": r["status"], "notes": r.get("notes", "")}})
    path = o / "scene.json"
    write_json(path, scene)
    return path
