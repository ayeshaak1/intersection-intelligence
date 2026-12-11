"""Offline processing pipeline orchestrator.  [Ours]

Stages (each reads the previous stage's file from the scene's output directory):
    track        video -> raw_tracking.json      (raw detections + raw ByteTrack records)
    register     video + raw -> registration.json (H_reg[t], quality, landmark validation)
    calibrate    config -> calibration.json       (H_cal, validation)
    trajectories raw + registration + calibration -> trajectories_raw.json / trajectories_clean.json
    export       -> scene.json (versioned data contract for the frontend)

Usage:
    .venv/Scripts/python.exe -m src.process_video configs/villahermosa.json --stages all
    .venv/Scripts/python.exe -m src.process_video configs/villahermosa.json --stages trajectories,export
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from .config import load_config, read_json, write_json

STAGES = ["track", "register", "calibrate", "trajectories", "crossings", "export"]


def stage_track(cfg):
    from .tracking import run_detection_tracking
    raw = run_detection_tracking(cfg["_video_path"], cfg["detection"], cfg["tracking"])
    write_json(cfg["_out"] / "raw_tracking.json", raw)
    print("track:", raw["meta"], raw["timing_ms"])


def stage_register(cfg):
    from .registration import run_registration
    raw = read_json(cfg["_out"] / "raw_tracking.json")
    reg = run_registration(cfg["_video_path"], raw, cfg["registration"])
    write_json(cfg["_out"] / "registration.json", reg)
    print("register:", reg["summary"])


def stage_calibrate(cfg):
    from .calibration import fit_calibration, fit_vanishing_point_calibration, validate_parallel_lines
    c = cfg["calibration"]
    raw = read_json(cfg["_out"] / "raw_tracking.json")
    size = (raw["meta"]["width"], raw["meta"]["height"])
    if c["method"] == "vanishing_point":
        cal = fit_vanishing_point_calibration(c, size)
        sens = {}
        for f in c.get("focal_px_sensitivity", []):
            alt = fit_vanishing_point_calibration({**c, "focal_px": f}, size)
            sens[str(f)] = alt["H_cal"]
        cal["H_cal_sensitivity"] = sens
    elif c["method"] == "correspondences":
        cal = fit_calibration(c["image_points_px"], c["plane_points"]); cal["method"] = "correspondences"
    else:
        raise ValueError(f"unknown calibration method {c['method']}")
    H = np.array(cal["H_cal"])
    cal["validation"] = validate_parallel_lines(H, c.get("validation_lines_px", {}), {"paseo_tabasco_parallel": 90.0})
    cal.update(assumption=c.get("assumption", ""), units="normalized (nu); not metric",
               reference_points_note=c.get("reference_points_note", ""), contact_point=c["contact_point"],
               roi_polygon_px=c["roi_polygon_px"], exclusion_polygons_px=c["exclusion_polygons_px"])
    write_json(cfg["_out"] / "calibration.json", cal, indent=2)
    print("calibrate:", {k: cal[k] for k in ("method", "horizon_y_px", "focal_px") if k in cal}, cal["validation"])


def stage_trajectories(cfg):
    from .trajectories import build_trajectories
    raw = read_json(cfg["_out"] / "raw_tracking.json")
    reg = read_json(cfg["_out"] / "registration.json")
    cal = read_json(cfg["_out"] / "calibration.json")
    out_raw, out_clean, report = build_trajectories(raw, reg, cal, cfg["trajectories"], cfg["detection"]["classes"])
    write_json(cfg["_out"] / "trajectories_raw.json", out_raw)
    write_json(cfg["_out"] / "trajectories_clean.json", out_clean)
    write_json(cfg["_out"] / "trajectories_report.json", report, indent=2)
    print("trajectories:", report["summary"])


def stage_crossings(cfg):
    from .config import PROJECT_ROOT
    from .crossings import find_crossings
    segs = read_json(cfg["_out"] / "trajectories_clean.json")["segments"]
    rp = PROJECT_ROOT / "configs" / f"{cfg['name']}_review.json"
    rv = read_json(rp) if rp.exists() else {}
    res = find_crossings(segs, cfg.get("crossings"), rv.get("tracks", {}))
    seen = rv.get("events_reviewed_on_video", {})
    for e in res["events"]:
        key = f"{e['segment_a']}|{e['segment_b']}"
        e["review"]["event_reviewed_on_video"] = key in seen
        e["review"]["evidence"] = seen.get(key)
    # order: reviewed on video, then identity-verified, then the rest (each by time)
    res["events"].sort(key=lambda e: (not e["review"]["event_reviewed_on_video"],
                                      not e["review"]["both_tracks_verified"], min(e["t_a"], e["t_b"])))
    for k, e in enumerate(res["events"]):
        e["event_id"] = f"E{k + 1:03d}"
    write_json(cfg["_out"] / "crossings.json", res, indent=1)
    ev = res["events"]
    print(f"crossings: {len(ev)} events ({sum(e['review']['both_tracks_verified'] for e in ev)} with both tracks verified);",
          "diagnostics:", res["diagnostics"])
    for e in ev[:8]:
        print("  ", e["event_id"], e["segment_a"], "x", e["segment_b"], f"gap {e['gap_s']:.2f}s angle {e['angle_deg']}",
              "verified" if e["review"]["both_tracks_verified"] else "")


def stage_export(cfg):
    from .export import export_scene
    path = export_scene(cfg)
    print("export:", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--stages", default="all", help=f"comma-separated subset of {STAGES} or 'all'")
    a = ap.parse_args()
    cfg = load_config(a.config)
    stages = STAGES if a.stages == "all" else a.stages.split(",")
    for s in stages:
        t0 = time.perf_counter()
        globals()[f"stage_{s}"](cfg)
        print(f"  [{s}] {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
