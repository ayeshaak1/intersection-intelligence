"""Multi-object tracking with ByteTrack, plus the detection+tracking video pass.

[Library] Ultralytics' BYTETracker: Kalman prediction, IoU cost, two-stage (high/low score)
          linear assignment via `lap`. We call it directly so raw detections stay available.
[Ours]    The video loop, timestamp capture, raw record formats and per-frame timing.

Important: the detector confidence threshold must be <= track_low_thresh, otherwise the
second (low-score) association stage of ByteTrack never receives any detections.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from .detection import Detector


def make_tracker(params: dict, frame_rate: float):
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace

    return BYTETracker(IterableSimpleNamespace(**params))


def check_threshold_config(det_conf: float, trk_params: dict) -> None:
    """Guard against the Phase 0/0B misconfiguration.

    Semantics in the installed versions (Ultralytics 8.4.233):
      detector (NMS) keeps boxes with   conf  >  det_conf
      ByteTrack stage 1 uses             score >= track_high_thresh
      ByteTrack stage 2 uses             track_low_thresh < score < track_high_thresh
      a new track starts only if         score >= new_track_thresh
    If det_conf > track_low_thresh, boxes in (track_low_thresh, det_conf] never reach stage 2;
    if det_conf >= track_high_thresh, stage 2 receives nothing at all. det_conf == track_low_thresh
    is the intended boundary: both filters then drop exactly the same boxes (score <= 0.10).
    """
    if det_conf > trk_params["track_low_thresh"]:
        raise ValueError(f"detector conf {det_conf} > track_low_thresh {trk_params['track_low_thresh']}: "
                         "ByteTrack's low-score association stage would be starved")
    if trk_params["track_low_thresh"] >= trk_params["track_high_thresh"]:
        raise ValueError("track_low_thresh must be < track_high_thresh")


def run_detection_tracking(video_path: str, det_cfg: dict, trk_params: dict, max_frames: int = 0,
                           warmup: int = 15, strict: bool = True) -> dict:
    """One pass over the video. Returns raw detections and raw track records, kept separate.

    Output (all coordinates in current-image pixels):
      frames:     [{"frame": i, "t_frame": i/fps, "t_pts": container timestamp (s)}]
      detections: [[cls, conf, x1, y1, x2, y2], ...] per frame   (before tracking)
      tracks:     [[track_id, cls, conf, x1, y1, x2, y2, det_idx], ...] per frame (ByteTrack output)
    """
    if strict:
        check_threshold_config(det_cfg["conf"], trk_params)
    classes = [int(k) for k in det_cfg["classes"]]
    detector = Detector(det_cfg["weights"], det_cfg["imgsz"], det_cfg["conf"], det_cfg["iou"], classes)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    meta = {"fps": fps, "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "frame_count_header": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}
    tracker = make_tracker(trk_params, fps)

    frames, dets_out, tracks_out = [], [], []
    t_det, t_trk = [], []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and i >= max_frames):
            break
        pts_s = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        t0 = time.perf_counter()
        d = detector(frame)
        t1 = time.perf_counter()
        rows = tracker.update(d.boxes, frame)
        t2 = time.perf_counter()
        if i >= warmup:
            t_det.append((t1 - t0) * 1000); t_trk.append((t2 - t1) * 1000)
        frames.append({"frame": i, "t_frame": i / fps, "t_pts": pts_s})
        dets_out.append(d.to_record())
        # rows: [x1, y1, x2, y2, track_id, score, cls, det_idx]
        tracks_out.append([[int(r[4]), int(r[6]), round(float(r[5]), 4),
                            *[round(float(v), 2) for v in r[:4]], int(r[7])] for r in rows])
        i += 1
    cap.release()
    meta["frames_decoded"] = i

    def stats(v):
        return {"mean": float(np.mean(v)), "p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95))} if v else {}

    return {"meta": meta, "detection": det_cfg, "tracking": trk_params, "frames": frames,
            "detections": dets_out, "tracks": tracks_out,
            "timing_ms": {"detect": stats(t_det), "track": stats(t_trk), "warmup_frames": warmup}}
