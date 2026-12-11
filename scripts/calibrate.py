"""Calibration utility.  [Ours]

Two modes:

  pick   Click image points on the reference frame and print them as JSON to paste into
         configs/<scene>.json (parallel_lines_px, reference_points_px, validation_lines_px,
         roi/exclusion polygons, registration landmarks). Nothing is written automatically,
         so a stray click can never silently change the calibration.
           left click = add point   u = undo   n = finish current group   q = quit and print
  verify Fit the calibration from the config and render:
           - verify_image.jpg : configured lines/points/polygons over the reference frame,
             plus a 1-nu road-plane grid projected back into the image (should follow the road)
           - verify_plane.jpg : the reference frame rectified into the road plane
         and print the independent parallel-line validation and the focal-length sensitivity.

Usage:
  .venv/Scripts/python.exe scripts/calibrate.py pick   configs/villahermosa.json
  .venv/Scripts/python.exe scripts/calibrate.py verify configs/villahermosa.json
"""
import argparse
import json
import pathlib
import sys

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.calibration import fit_vanishing_point_calibration, validate_parallel_lines
from src.config import load_config
from src.geometry import apply_homography


def reference_frame(cfg):
    p = cfg["_out"] / "reference_frame.png"
    if p.exists():
        return cv2.imread(str(p))
    cap = cv2.VideoCapture(cfg["_video_path"]); ok, fr = cap.read(); cap.release()
    if not ok:
        raise SystemExit(f"cannot read {cfg['_video_path']}")
    cv2.imwrite(str(p), fr)
    return fr


def pick(cfg):
    img = reference_frame(cfg); groups, cur = [], []
    scale = min(1.0, 1600 / img.shape[1])

    def redraw():
        v = img.copy()
        for g in groups + [cur]:
            for i, p in enumerate(g):
                cv2.circle(v, p, 4, (0, 255, 255), -1)
                if i:
                    cv2.line(v, g[i - 1], p, (0, 255, 255), 1)
        cv2.imshow("pick", cv2.resize(v, None, fx=scale, fy=scale))

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            cur.append((int(round(x / scale)), int(round(y / scale)))); redraw()

    cv2.namedWindow("pick"); cv2.setMouseCallback("pick", on_mouse); redraw()
    while True:
        k = cv2.waitKey(50) & 0xFF
        if k == ord("u") and cur:
            cur.pop(); redraw()
        elif k == ord("n") and cur:
            groups.append(list(cur)); cur.clear(); redraw()
        elif k == ord("q") or cv2.getWindowProperty("pick", cv2.WND_PROP_VISIBLE) < 1:
            break
    if cur:
        groups.append(list(cur))
    cv2.destroyAllWindows()
    print(json.dumps([[list(p) for p in g] for g in groups]))


def verify(cfg):
    c = cfg["calibration"]; img = reference_frame(cfg); h, w = img.shape[:2]
    cal = fit_vanishing_point_calibration(c, (w, h)); H = np.array(cal["H_cal"]); Hi = np.linalg.inv(H)
    v = img.copy()
    for p, q in c["parallel_lines_px"]:
        cv2.line(v, tuple(p), tuple(q), (0, 255, 255), 2)
    for lines in c.get("validation_lines_px", {}).values():
        for p, q in lines:
            cv2.line(v, tuple(p), tuple(q), (255, 200, 0), 2)
    for p in c["reference_points_px"]:
        cv2.circle(v, tuple(p), 7, (0, 0, 255), 2)
    cv2.polylines(v, [np.array(c["roi_polygon_px"], np.int32)], True, (0, 255, 0), 2)
    for poly in c["exclusion_polygons_px"].values():
        cv2.polylines(v, [np.array(poly, np.int32)], True, (0, 0, 255), 2)
    for k in np.arange(-6, 9):                                       # grid lines x = k and y = k
        for line in (np.c_[np.full(200, k), np.linspace(-6, 6, 200)], np.c_[np.linspace(-6, 9, 200), np.full(200, k)]):
            img_pts, ok = apply_homography(Hi, line)
            inside = ok & (img_pts[:, 1] > c["roi_polygon_px"][0][1])
            if inside.sum() > 1:
                cv2.polylines(v, [img_pts[inside].astype(np.int32)], False, (255, 255, 255), 1, cv2.LINE_AA)
    out = cfg["_out"]
    cv2.imwrite(str(out / "verify_image.jpg"), v)
    k = 120.0; S = np.array([[k, 0, 3 * k], [0, k, 3 * k], [0, 0, 1]])
    cv2.imwrite(str(out / "verify_plane.jpg"), cv2.warpPerspective(img, S @ H, (int(10 * k), int(7 * k))))
    print("horizon y =", round(cal["horizon_y_px"], 1), "| vanishing-point line distances px:",
          [round(d, 2) for d in cal["vanishing_point_line_dist_px"]])
    print("independent validation:", json.dumps(validate_parallel_lines(H, c.get("validation_lines_px", {}),
                                                                          {"paseo_tabasco_parallel": 90.0})))
    for f in c.get("focal_px_sensitivity", []):
        alt = np.array(fit_vanishing_point_calibration({**c, "focal_px": f}, (w, h))["H_cal"])
        print(f"f={f}:", json.dumps(validate_parallel_lines(alt, c.get("validation_lines_px", {}), {"paseo_tabasco_parallel": 90.0})))
    print("wrote", out / "verify_image.jpg", "and", out / "verify_plane.jpg")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["pick", "verify"]); ap.add_argument("config")
    a = ap.parse_args(); cfg = load_config(a.config)
    pick(cfg) if a.mode == "pick" else verify(cfg)
