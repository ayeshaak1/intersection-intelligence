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
from .simulation import MULTIPLIER_RANGE


def _flat(H):
    return None if H is None else [round(float(v), 9) for v in np.asarray(H).ravel()]


def calibration_uncertainty(cal_cfg: dict, cal: dict) -> dict:
    """Scene-specific calibration uncertainty, read from the scene config (calibration.uncertainty).

    Values that were not established for a scene are exported as None (unknown), never borrowed
    from another scene."""
    u = cal_cfg.get("uncertainty", {})
    out = {"focal_px_assumed": cal.get("focal_px"),
           "focal_px_sensitivity_range": list(cal.get("H_cal_sensitivity", {}).keys())}
    for group in u.get("parallel_line_groups", []):
        out[f"{group}_lines"] = cal.get("validation", {}).get(group)
    out["contact_point_offset_nu_p50"] = u.get("contact_point_offset_nu_p50")
    out["note"] = u.get("note", "scene-specific uncertainty not established; unknown values are null")
    return out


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
                        "uncertainty": calibration_uncertainty(cfg["calibration"], cal),
                        "validation": cal["validation"], "focal_px": cal.get("focal_px"),
                        "roi_polygon_px": cal["roi_polygon_px"], "exclusion_polygons_px": excl,
                        "roi_polygon_nu": np.round(roi_nu, 4).tolist(), "exclusion_polygons_nu": excl_nu,
                        "view_bounds_nu": [round(float(xs.min()), 3), round(float(ys.min()), 3),
                                           round(float(xs.max()), 3), round(float(ys.max()), 3)]},
        "tracks": [],
        "events": [],
        "events_definition": ("Observed crossing events: points where the road-plane paths of two different "
                              "road users intersect. gap_s = |t_a - t_b| is the observed point-arrival time gap "
                              "in seconds. It is not post-encroachment time, time-to-collision, a collision "
                              "probability or a safety score. review.both_tracks_verified refers to manual identity "
                              "review of the two tracks, not to validation of the event."),
        "crossing_params": None,
        "simulation": {
            "model": "t_new = t_start + (t_original - t_start) / speed_multiplier + entry_delay",
            "inverse": "t_original = t_start + (tau - t_start - entry_delay) * speed_multiplier",
            "t_start": "first sample time of the user's segment (tracks[].t_start)",
            "speed_multiplier_range": list(MULTIPLIER_RANGE),
            "entry_delay_range_s": [-5.0, 5.0],
            "assumptions": ["Paths are fixed: a simulated user follows its observed path exactly.",
                            "Road users do not react to the simulated change; the other user keeps its observed timing.",
                            "speed_multiplier is relative and dimensionless; no physical speeds are measured.",
                            "Outputs are simulated arrival-time gaps only, not collision predictions or safety measures."],
        },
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
    cpath = o / "crossings.json"
    if cpath.exists():
        cr = read_json(cpath)
        scene["events"] = cr["events"]
        scene["crossing_params"] = {k: v for k, v in cr["params"].items()}
    path = o / "scene.json"
    write_json(path, scene)
    return path
