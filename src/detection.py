"""Object detection with a pretrained YOLO11n model.

[Pretrained] The model weights (COCO, 80 classes) were trained by Ultralytics; we do not train.
[Library]    Ultralytics handles letterboxing, inference and non-maximum suppression.
[Ours]       Class filtering, the raw-detection record format and timing capture.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FrameDetections:
    """Raw detections for one frame, before any tracking.

    xyxy: (N, 4) float32 pixel boxes in the *current* image; conf: (N,); cls: (N,) COCO ids.
    boxes: the Ultralytics Boxes object (numpy-backed) — passed unchanged to the tracker.
    """
    xyxy: np.ndarray
    conf: np.ndarray
    cls: np.ndarray
    boxes: object
    infer_ms: float

    def to_record(self) -> list[list[float]]:
        """Compact JSON-serialisable rows: [cls, conf, x1, y1, x2, y2]."""
        return [[int(c), round(float(s), 4), *[round(float(v), 2) for v in b]]
                for b, s, c in zip(self.xyxy, self.conf, self.cls)]


class Detector:
    def __init__(self, weights: str, imgsz: int, conf: float, iou: float, classes: list[int], device: str = "cpu"):
        from ultralytics import YOLO  # imported lazily so unit tests don't need torch

        self.model = YOLO(weights)
        self.kw = dict(imgsz=imgsz, conf=conf, iou=iou, classes=classes, device=device, verbose=False)

    def __call__(self, frame_bgr: np.ndarray) -> FrameDetections:
        r = self.model.predict(frame_bgr, **self.kw)[0]
        b = r.boxes.cpu().numpy()
        return FrameDetections(b.xyxy.astype(np.float32), b.conf.astype(np.float32),
                               b.cls.astype(np.int32), b, float(r.speed["inference"]))
