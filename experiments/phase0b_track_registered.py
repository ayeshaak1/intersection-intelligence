"""Phase 0B experiment: detection + tracking on slowly drifting (hovering drone) footage,
with per-frame registration of each frame back to frame 0.

Tracking runs in raw image coordinates (IoU matching tolerates slow drift); trajectory
points are then mapped into reference (frame-0) coordinates with a per-frame homography
H_t estimated from ORB features + RANSAC on the static background.

Usage:
    .venv/Scripts/python.exe experiments/phase0b_track_registered.py VIDEO --imgsz 1280 --out runs/phase0b/villahermosa_1280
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

ROAD_CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
WARMUP_FRAMES = 15
REG_SCALE = 0.5  # register on half-resolution frames for speed


class Registrar:
    """Estimate H_t: frame t pixels -> reference frame pixels (planar scene assumption)."""

    def __init__(self, ref_bgr):
        self.orb = cv2.ORB_create(4000)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.S = np.diag([REG_SCALE, REG_SCALE, 1.0])
        self.kr, self.dr = self.orb.detectAndCompute(self._gray(ref_bgr), None)

    def _gray(self, bgr):
        return cv2.cvtColor(cv2.resize(bgr, None, fx=REG_SCALE, fy=REG_SCALE), cv2.COLOR_BGR2GRAY)

    def estimate(self, bgr):
        k, d = self.orb.detectAndCompute(self._gray(bgr), None)
        m = self.bf.match(d, self.dr)
        src = np.float32([k[x.queryIdx].pt for x in m]); dst = np.float32([self.kr[x.trainIdx].pt for x in m])
        Hs, inl = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
        inl = inl.ravel().astype(bool)
        resid = np.linalg.norm(cv2.perspectiveTransform(src[inl][None], Hs)[0] - dst[inl], axis=1) / REG_SCALE
        # conjugate by the scaling so H works on full-resolution pixel coordinates
        H = np.linalg.inv(self.S) @ Hs @ self.S
        return H, int(inl.sum()), float(np.median(resid))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model = YOLO("yolo11n.pt")
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    raw_tracks, reg_tracks = defaultdict(list), defaultdict(list)
    regs, reg_stats, timing = [], [], {"det_track": [], "register": []}
    ref = None; i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if ref is None:
            ref = fr.copy(); registrar = Registrar(ref)
        t0 = time.perf_counter()
        r = model.track(fr, persist=True, tracker="bytetrack.yaml", imgsz=a.imgsz, conf=a.conf,
                        classes=list(ROAD_CLASSES), device="cpu", verbose=False)[0]
        t1 = time.perf_counter()
        Ht, n_inl, resid = registrar.estimate(fr) if i else (np.eye(3), -1, 0.0)
        t2 = time.perf_counter()
        if i >= WARMUP_FRAMES:
            timing["det_track"].append((t1 - t0) * 1000); timing["register"].append((t2 - t1) * 1000)
        regs.append(Ht.tolist()); reg_stats.append((n_inl, resid))
        b = r.boxes
        if b.id is not None:
            xyxy = b.xyxy.numpy()
            pts = np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, xyxy[:, 3]], 1).astype(np.float32)
            pts0 = cv2.perspectiveTransform(pts[None], Ht)[0]
            for (x, y), (x0, y0), tid, c, cf in zip(pts, pts0, b.id.int().tolist(), b.cls.int().tolist(), b.conf.tolist()):
                raw_tracks[tid].append((i, float(x), float(y), c, cf))
                reg_tracks[tid].append((i, float(x0), float(y0), c, cf))
        i += 1
    cap.release()

    json.dump({str(k): v for k, v in reg_tracks.items()}, open(out / "tracks.json", "w"))
    json.dump({str(k): v for k, v in raw_tracks.items()}, open(out / "tracks_raw.json", "w"))
    json.dump(regs, open(out / "registration.json", "w"))

    lengths = [len(v) for v in reg_tracks.values()]
    disp = [np.hypot(v[-1][1] - v[0][1], v[-1][2] - v[0][2]) for v in reg_tracks.values()]
    resid = [s[1] for s in reg_stats[1:]]; inl = [s[0] for s in reg_stats[1:]]
    summary = {
        "video": a.video, "imgsz": a.imgsz, "frames": i, "fps": fps,
        "timing_ms_steady_state": {k: {"mean": statistics.fmean(v), "p50": float(np.percentile(v, 50)),
                                       "p95": float(np.percentile(v, 95))} for k, v in timing.items()},
        "registration": {"inliers_min": int(min(inl)), "inliers_p50": float(np.median(inl)),
                         "residual_px_p50": float(np.median(resid)), "residual_px_max": float(max(resid))},
        "unique_track_ids": len(reg_tracks),
        "short_tracks_lt_1s": sum(l < fps for l in lengths),
        "tracks_ge_2s": sum(l >= 2 * fps for l in lengths),
        "tracks_moving_gt_200px": int(sum(d > 200 for d in disp)),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    canvas = ref.copy(); rng = np.random.default_rng(0)
    for tid, p in reg_tracks.items():
        if len(p) < fps:
            continue
        col = tuple(int(c) for c in rng.integers(60, 255, 3))
        cv2.polylines(canvas, [np.array([[q[1], q[2]] for q in p], np.int32)], False, col, 2)
    cv2.imwrite(str(out / "trajectories.jpg"), canvas)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
