"""Prepare the static assets the dashboard needs, from existing pipeline outputs.  [Ours]

No inference is run. Writes to frontend/public/demo/:
  scene.json      copy of outputs/<scene>/scene.json (schema 0.2.0)
  overlay.json    per-frame tracker boxes in video pixels: {"frames": [[id,x1,y1,x2,y2, id,...], ...]}
  birdseye.jpg    reference frame rectified into the road plane (ROI only)
  birdseye.json   {"bounds_nu": [xmin, ymin, xmax, ymax], "px_per_nu": k} placement of birdseye.jpg
  footage.<ext>   unmodified copy of the source video (licence per scene, attribution shown in the UI)
  map.json        copy of configs/<scene>_map.json (hand-traced static map), if the scene has one

Licences of derived media follow each source (Villahermosa CC BY-SA 4.0; Taiwan Pexels License):
see data/DATA_SOURCES.md.

Usage: .venv/Scripts/python.exe scripts/prepare_demo_assets.py configs/villahermosa.json
       .venv/Scripts/python.exe scripts/prepare_demo_assets.py configs/taiwan.json taiwan
       (optional 2nd argument: write to frontend/public/demo/<subdir>/; birdseye.* is skipped when the
        scene has no reference_frame.png; the footage keeps its container extension)
"""
import pathlib
import shutil
import sys

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_config, read_json, write_json


def main():
    cfg = load_config(sys.argv[1]); o = cfg["_out"]
    sub = sys.argv[2] if len(sys.argv) > 2 else ""
    dst = ROOT / "frontend" / "public" / "demo" / sub; dst.mkdir(parents=True, exist_ok=True)
    scene = read_json(o / "scene.json")
    write_json(dst / "scene.json", scene)

    raw = read_json(o / "raw_tracking.json")
    frames = [[int(round(v)) for r in rows for v in (r[0], r[3], r[4], r[5], r[6])] for rows in raw["tracks"]]
    write_json(dst / "overlay.json", {"format": "per frame: id,x1,y1,x2,y2 repeated (video pixels)", "frames": frames})

    cal = read_json(o / "calibration.json"); H = np.array(cal["H_cal"])
    if (o / "reference_frame.png").exists():
        write_birdseye(o, dst, scene, cal, H)

    map_src = ROOT / "configs" / f"{cfg['name']}_map.json"  # hand-traced static map, if the scene has one
    if map_src.exists():
        shutil.copyfile(map_src, dst / "map.json")

    video_name = "footage.webm" if not sub else "footage" + pathlib.Path(cfg["_video_path"]).suffix
    shutil.copyfile(cfg["_video_path"], dst / video_name)
    for f in sorted(dst.iterdir()):
        print(f"{f.name:15s} {f.stat().st_size / 1e6:6.2f} MB")


def write_birdseye(o, dst, scene, cal, H):
    x0, y0, x1, y1 = scene["calibration"]["view_bounds_nu"]
    pad, k = 0.3, 200.0
    b = [x0 - pad, y0 - pad, x1 + pad, y1 + pad]
    S = np.array([[k, 0, -b[0] * k], [0, k, -b[1] * k], [0, 0, 1]])
    size = (int((b[2] - b[0]) * k), int((b[3] - b[1]) * k))
    ref = cv2.imread(str(o / "reference_frame.png"))
    mask = np.zeros(ref.shape[:2], np.uint8); cv2.fillPoly(mask, [np.array(cal["roi_polygon_px"], np.int32)], 255)
    bg = cv2.warpPerspective(cv2.bitwise_and(ref, ref, mask=mask), S @ H, size)
    cv2.imwrite(str(dst / "birdseye.jpg"), bg, [cv2.IMWRITE_JPEG_QUALITY, 82])
    write_json(dst / "birdseye.json", {"bounds_nu": [round(v, 4) for v in b], "px_per_nu": k,
                                       "note": "reference frame 0 warped by H_cal; ROI only"})



if __name__ == "__main__":
    main()
