"""Phase 0 experiment: YOLO11n + ByteTrack on a stationary intersection video (CPU).

Measures steady-state per-frame latency and computes ground-truth-free track
quality proxies. Not part of the application; kept for reproducibility.

Usage:
    .venv/Scripts/python.exe experiments/phase0_track_benchmark.py VIDEO --imgsz 640 --out runs/phase0/640
"""
import argparse
import json
import pathlib
import statistics
import time
from collections import defaultdict

import cv2
import numpy as np
from ultralytics import YOLO

# COCO class ids relevant to road users
ROAD_CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
WARMUP_FRAMES = 15
EDGE_MARGIN = 0.04  # fraction of width/height counted as "image border"


def pct(values, q):
    return float(np.percentile(values, q)) if values else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--save-video-frames", type=int, default=300, help="annotated frames to write")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO("yolo11n.pt")  # reuse existing local weights

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    tracks = defaultdict(list)  # id -> [(frame, cx, cy_bottom, cls, conf)]
    timing = {"pre": [], "inf": [], "post": [], "wall": []}
    det_counts = []
    first_frame = None
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok or (args.max_frames and i >= args.max_frames):
            break
        if first_frame is None:
            first_frame = frame.copy()
        t0 = time.perf_counter()
        r = model.track(frame, persist=True, tracker="bytetrack.yaml", imgsz=args.imgsz,
                        conf=args.conf, classes=list(ROAD_CLASSES), device="cpu", verbose=False)[0]
        wall = (time.perf_counter() - t0) * 1000
        if i >= WARMUP_FRAMES:
            timing["pre"].append(r.speed["preprocess"])
            timing["inf"].append(r.speed["inference"])
            timing["post"].append(r.speed["postprocess"])
            timing["wall"].append(wall)  # includes tracker update
        b = r.boxes
        det_counts.append(len(b))
        if b.id is not None:
            for (x1, y1, x2, y2), tid, c, cf in zip(b.xyxy.tolist(), b.id.int().tolist(),
                                                    b.cls.int().tolist(), b.conf.tolist()):
                # bottom-centre: the point that touches the road, which is what a homography maps
                tracks[tid].append((i, (x1 + x2) / 2, y2, c, cf))
        if i < args.save_video_frames:
            writer.write(r.plot(line_width=1, font_size=0.4))
        i += 1
    cap.release()
    writer.release()

    # ---- track quality proxies ----
    def at_edge(x, y):
        return x < EDGE_MARGIN * W or x > (1 - EDGE_MARGIN) * W or y > (1 - EDGE_MARGIN) * H

    lengths, class_flips, mid_births, mid_deaths, short = [], 0, 0, 0, 0
    per_class = defaultdict(int)
    displacements = []
    for tid, pts in tracks.items():
        lengths.append(len(pts))
        classes = [p[3] for p in pts]
        majority = max(set(classes), key=classes.count)
        per_class[ROAD_CLASSES[majority]] += 1
        if len(set(classes)) > 1:
            class_flips += 1
        if len(pts) < fps:  # shorter than 1 second
            short += 1
        mid_births += not at_edge(pts[0][1], pts[0][2]) and pts[0][0] > 0
        mid_deaths += not at_edge(pts[-1][1], pts[-1][2]) and pts[-1][0] < i - 1
        displacements.append(float(np.hypot(pts[-1][1] - pts[0][1], pts[-1][2] - pts[0][2])))

    summary = {
        "video": args.video, "imgsz": args.imgsz, "conf": args.conf, "frames": i, "fps": fps,
        "resolution": [W, H],
        "timing_ms_steady_state": {k: {"mean": statistics.fmean(v), "p50": pct(v, 50), "p95": pct(v, 95)}
                                   for k, v in timing.items()},
        "effective_fps": 1000 / statistics.fmean(timing["wall"]),
        "detections_per_frame_mean": statistics.fmean(det_counts),
        "unique_track_ids": len(tracks),
        "tracks_by_majority_class": dict(per_class),
        "track_length_frames": {"p50": pct(lengths, 50), "p90": pct(lengths, 90), "max": max(lengths)},
        "short_tracks_lt_1s": short,
        "tracks_with_class_flip": class_flips,
        "tracks_born_mid_frame": int(mid_births),
        "tracks_died_mid_frame": int(mid_deaths),
        "tracks_moving_gt_200px": sum(d > 200 for d in displacements),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    with open(out / "tracks.json", "w") as f:
        json.dump({str(k): v for k, v in tracks.items()}, f)

    # ---- trajectory overlay ----
    canvas = first_frame.copy()
    rng = np.random.default_rng(0)
    for tid, pts in tracks.items():
        if len(pts) < fps:
            continue
        color = tuple(int(c) for c in rng.integers(60, 255, 3))
        poly = np.array([[p[1], p[2]] for p in pts], np.int32)
        cv2.polylines(canvas, [poly], False, color, 2)
        cv2.putText(canvas, str(tid), tuple(poly[-1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.imwrite(str(out / "trajectories.jpg"), canvas)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
