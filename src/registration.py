"""Per-frame camera registration: current-image pixels -> reference-frame pixels.

    p_ref ~ H_reg[t] · p_t

This is NOT road-plane calibration (see calibration.py). Registration only undoes camera
motion (drone drift) so all trajectories share the reference frame's pixel grid.

[Library] OpenCV: ORB features (Rublee et al.), brute-force Hamming matching, RANSAC
          homography fitting (Fischler & Bolles), template matching.
[Ours]    Masking of detected road users, quality gates and failure status, the
          independent landmark validation, and the per-frame record format.

Why a homography: points on a single plane, or any scene under pure camera rotation, are
related between two views exactly by a homography. A hovering drone mostly rotates
(gimbal/yaw), with small translation, so residual parallax on off-plane structures is small.
RANSAC rejects the remaining outliers (moving vehicles that escaped the mask, parallax).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import apply_homography


@dataclass
class RegistrationParams:
    scale: float = 0.5
    n_features: int = 4000
    ransac_reproj_px: float = 2.0       # in full-resolution pixels
    ratio_test: float = 0.8
    mask_detections: bool = True
    box_mask_margin_px: int = 6
    min_inliers: int = 100
    min_inlier_ratio: float = 0.25
    max_median_residual_px: float = 3.0
    max_scale_change: float = 0.25
    max_corner_shift_px: float = 250.0

    @classmethod
    def from_config(cls, d: dict) -> "RegistrationParams":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


def build_static_mask(shape_hw: tuple[int, int], boxes_xyxy: np.ndarray, margin: int,
                      exclusion_polygons: list | None = None) -> np.ndarray:
    """uint8 mask (255 = usable for features). Detected road users and exclusion polygons are 0."""
    h, w = shape_hw
    mask = np.full((h, w), 255, np.uint8)
    for x1, y1, x2, y2 in np.asarray(boxes_xyxy).reshape(-1, 4):
        cv2.rectangle(mask, (int(x1) - margin, int(y1) - margin), (int(x2) + margin, int(y2) + margin), 0, -1)
    for poly in exclusion_polygons or []:
        cv2.fillPoly(mask, [np.asarray(poly, np.int32)], 0)
    return mask


def validate_homography(H: np.ndarray | None, width: int, height: int, p: RegistrationParams) -> tuple[bool, str, dict]:
    """Sanity-check a frame->reference homography. Returns (ok, reason, metrics).

    scale_change: |sqrt(|det(A)|) - 1| where A is H's upper-left 2x2 (local area scale).
    corner_shift: largest displacement of the four image corners under H.
    """
    if H is None or not np.isfinite(H).all():
        return False, "no_homography", {}
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], float)
    mapped, valid = apply_homography(H, corners)
    if not valid.all():
        return False, "corner_maps_to_infinity", {}
    scale_change = abs(np.sqrt(abs(np.linalg.det(H[:2, :2]))) - 1.0)
    corner_shift = float(np.max(np.linalg.norm(mapped - corners, axis=1)))
    m = {"scale_change": float(scale_change), "corner_shift_px": corner_shift}
    if scale_change > p.max_scale_change:
        return False, "implausible_scale_change", m
    if corner_shift > p.max_corner_shift_px:
        return False, "implausible_corner_shift", m
    return True, "", m


class Registrar:
    """Registers frames to a fixed reference frame (no chaining, so no accumulated drift)."""

    def __init__(self, ref_bgr: np.ndarray, ref_boxes: np.ndarray, params: RegistrationParams,
                 exclusion_polygons: list | None = None):
        self.p = params
        self.excl = exclusion_polygons or []
        self.h, self.w = ref_bgr.shape[:2]
        self.orb = cv2.ORB_create(params.n_features)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.S = np.diag([params.scale, params.scale, 1.0])
        self.kr, self.dr = self._features(ref_bgr, ref_boxes)

    def _features(self, bgr, boxes):
        boxes = boxes if self.p.mask_detections else np.zeros((0, 4))
        mask = build_static_mask((self.h, self.w), boxes, self.p.box_mask_margin_px, self.excl)
        s = self.p.scale
        g = cv2.cvtColor(cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        m = cv2.resize(mask, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
        return self.orb.detectAndCompute(g, m)

    def estimate(self, bgr: np.ndarray, boxes: np.ndarray) -> dict:
        """Return a per-frame record; H_reg is None when registration fails (never identity)."""
        rec = {"status": "failed", "reason": "", "H_reg": None, "n_keypoints": 0, "n_matches": 0,
               "n_inliers": 0, "inlier_ratio": 0.0, "residual_px_median": None, "residual_px_p95": None}
        k, d = self._features(bgr, boxes)
        rec["n_keypoints"] = len(k)
        if d is None or len(k) < 8:
            rec["reason"] = "too_few_keypoints"; return rec
        # Lowe ratio test: keep a match only if clearly better than the 2nd-best candidate
        # (rejects ambiguous matches on repetitive textures such as crosswalk stripes).
        pairs = self.bf.knnMatch(d, self.dr, k=2)
        good = [m for m, n in (x for x in pairs if len(x) == 2) if m.distance < self.p.ratio_test * n.distance]
        rec["n_matches"] = len(good)
        if len(good) < 8:
            rec["reason"] = "too_few_matches"; return rec
        src = np.float32([k[m.queryIdx].pt for m in good])
        dst = np.float32([self.kr[m.trainIdx].pt for m in good])
        Hs, inl = cv2.findHomography(src, dst, cv2.RANSAC, self.p.ransac_reproj_px * self.p.scale)
        if Hs is None:
            rec["reason"] = "ransac_failed"; return rec
        inl = inl.ravel().astype(bool)
        res = np.linalg.norm(cv2.perspectiveTransform(src[inl][None], Hs)[0] - dst[inl], axis=1) / self.p.scale
        H = np.linalg.inv(self.S) @ Hs @ self.S          # conjugate: half-res H -> full-res H
        H = H / H[2, 2]
        rec.update(n_inliers=int(inl.sum()), inlier_ratio=float(inl.mean()),
                   residual_px_median=float(np.median(res)), residual_px_p95=float(np.percentile(res, 95)),
                   H_candidate=H.tolist())  # diagnostics only: never used downstream when status != ok
        ok, reason, metrics = validate_homography(H, self.w, self.h, self.p)
        rec.update(metrics)
        if not ok:
            rec["reason"] = reason; return rec
        if rec["n_inliers"] < self.p.min_inliers:
            rec["reason"] = "too_few_inliers"; return rec
        if rec["inlier_ratio"] < self.p.min_inlier_ratio:
            rec["reason"] = "low_inlier_ratio"; return rec
        if rec["residual_px_median"] > self.p.max_median_residual_px:
            rec["reason"] = "high_residual"; return rec
        rec.update(status="ok", H_reg=H.tolist())
        return rec


def landmark_offsets(ref_gray: np.ndarray, frame_bgr: np.ndarray, H_reg: np.ndarray, landmarks: list,
                     patch: int = 41, search: int = 15) -> list[dict]:
    """Independent validation: warp the frame into reference coordinates with H_reg, then locate
    a reference patch around each static landmark by normalised cross-correlation (no ORB).
    If registration were perfect, every landmark would be found at offset (0, 0).
    """
    h, w = ref_gray.shape
    warped = cv2.cvtColor(cv2.warpPerspective(frame_bgr, np.asarray(H_reg), (w, h)), cv2.COLOR_BGR2GRAY)
    r, out = patch // 2, []
    for name, (x, y) in landmarks:
        x, y = int(round(x)), int(round(y))
        tpl = ref_gray[y - r:y + r + 1, x - r:x + r + 1]
        win = warped[y - r - search:y + r + search + 1, x - r - search:x + r + search + 1]
        if tpl.shape != (patch, patch) or win.shape != (patch + 2 * search, patch + 2 * search):
            out.append({"name": name, "status": "out_of_bounds"}); continue
        score = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
        _, best, _, (bx, by) = cv2.minMaxLoc(score)
        dx, dy = bx - search, by - search
        out.append({"name": name, "status": "ok", "dx": int(dx), "dy": int(dy),
                    "err_px": float(np.hypot(dx, dy)), "ncc": float(best)})
    return out


def run_registration(video_path: str, raw: dict, reg_cfg: dict, landmark_every: int = 15) -> dict:
    """Register every frame to the reference frame. Uses raw detections to mask road users."""
    p = RegistrationParams.from_config(reg_cfg)
    ref_idx = reg_cfg.get("reference_frame", 0)
    landmarks = reg_cfg.get("landmarks_px", [])
    cap = cv2.VideoCapture(video_path)
    frames = []
    i = 0
    registrar = None
    ref_gray = None
    # The reference frame must be read first; we require ref_idx == 0 to keep a single pass.
    if ref_idx != 0:
        raise NotImplementedError("reference_frame other than 0 is not supported yet")
    import time
    times = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        boxes = np.array([d[2:6] for d in raw["detections"][i]], float).reshape(-1, 4)
        t0 = time.perf_counter()
        if i == ref_idx:
            registrar = Registrar(fr, boxes, p, reg_cfg.get("static_exclusion_polygons_px"))
            ref_gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            rec = {"status": "reference", "reason": "", "H_reg": np.eye(3).tolist(), "n_keypoints": len(registrar.kr),
                   "n_matches": None, "n_inliers": None, "inlier_ratio": None,
                   "residual_px_median": 0.0, "residual_px_p95": 0.0}
        else:
            rec = registrar.estimate(fr, boxes)
        times.append((time.perf_counter() - t0) * 1000)
        rec["frame"] = i
        if landmarks and i % landmark_every == 0:
            H_eval = rec["H_reg"] if rec["H_reg"] is not None else rec.get("H_candidate")
            if H_eval is not None:  # failed frames are evaluated too (diagnostics), flagged by status
                rec["landmarks"] = landmark_offsets(ref_gray, fr, np.array(H_eval), landmarks)
        frames.append(rec)
        i += 1
    cap.release()
    ok = [f for f in frames if f["status"] == "ok"]
    min_ncc = reg_cfg.get("landmark_min_ncc", 0.7)
    lm = [l["err_px"] for f in frames if f["status"] == "ok" for l in f.get("landmarks", [])
          if l.get("status") == "ok" and l["ncc"] >= min_ncc]
    lm_failed = [l["err_px"] for f in frames if f["status"] == "failed" for l in f.get("landmarks", [])
                 if l.get("status") == "ok" and l["ncc"] >= min_ncc]
    summary = {
        "frames": len(frames), "ok": len(ok), "failed": sum(f["status"] == "failed" for f in frames),
        "failure_reasons": {r: sum(f["reason"] == r for f in frames) for r in {f["reason"] for f in frames if f["reason"]}},
        "inliers_min": min((f["n_inliers"] for f in ok), default=None),
        "inlier_ratio_min": min((f["inlier_ratio"] for f in ok), default=None),
        "residual_px_median_p50": float(np.median([f["residual_px_median"] for f in ok])) if ok else None,
        "residual_px_median_max": max((f["residual_px_median"] for f in ok), default=None),
        "landmark_err_px_p50": float(np.median(lm)) if lm else None,
        "landmark_err_px_p95": float(np.percentile(lm, 95)) if lm else None,
        "landmark_err_px_max": float(max(lm)) if lm else None,
        "landmark_checks": len(lm), "landmark_min_ncc": min_ncc,
        "failed_frames_candidate_landmark_err_px_p50": float(np.median(lm_failed)) if lm_failed else None,
        "failed_frames_candidate_landmark_err_px_max": float(max(lm_failed)) if lm_failed else None,
        "time_ms_p50": float(np.median(times)),
    }
    return {"reference_frame": ref_idx, "params": p.__dict__, "summary": summary, "frames": frames}
