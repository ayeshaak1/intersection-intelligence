"""Trajectory extraction, validation, conservative cleaning.  [Ours]

Per raw track sample (one ByteTrack box in one frame):
    image box -> contact point (bottom_center | center) -> H_reg[t] -> reference px -> H_cal -> plane (nu)

Validity of a sample = registration ok at that frame AND box not clipped by the image
border AND reference point inside the analysis region (ROI minus excluded surfaces).

Cleaning (per track), producing segments:
  1. keep valid samples;
  2. split wherever consecutive valid samples are separated by an invalid observation
     (failed registration / excluded region / clipped box) or by a gap longer than
     max_interp_gap_frames — no artificial path segment is ever created across those;
  3. fill short gaps caused only by missed detections with linear interpolation in the
     plane (flagged interpolated=True), only if registration is ok on the gap frames;
  4. smooth with a small Savitzky-Golay filter (local quadratic least squares), recording
     the largest displacement smoothing introduced;
  5. drop segments shorter than min_duration_s; flag (not drop) near-stationary segments.

Raw (all samples + flags) and cleaned (segments) outputs are kept separately.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from .calibration import CONTACT_POINT_MODES, Region, contact_points
from .geometry import apply_homography

VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle"}


def savgol_coefficients(window: int, polyorder: int) -> np.ndarray:
    """Savitzky-Golay smoothing weights: fit a degree-`polyorder` polynomial to `window`
    samples by least squares and evaluate it at the centre. Row 0 of pinv(V) gives the
    constant term, i.e. the fitted value at offset 0."""
    if window % 2 == 0 or window <= polyorder:
        raise ValueError("window must be odd and > polyorder")
    half = window // 2
    V = np.vander(np.arange(-half, half + 1), polyorder + 1, increasing=True)
    return np.linalg.pinv(V)[0]


def savgol_smooth(xy: np.ndarray, window: int = 7, polyorder: int = 2) -> np.ndarray:
    """Smooth an (N, 2) path. Segments shorter than the window are returned unchanged.
    Edges: fit one polynomial to the first/last `window` samples and evaluate it there
    (same idea as scipy's mode='interp'), so no padding values are invented.
    Complexity O(N * window)."""
    xy = np.asarray(xy, float)
    n = len(xy)
    if n < window:
        return xy.copy()
    half = window // 2
    c = savgol_coefficients(window, polyorder)
    out = np.empty_like(xy)
    for d in range(2):
        out[half:n - half, d] = np.convolve(xy[:, d], c[::-1], mode="valid")
        for idx, sl in ((range(half), slice(0, window)), (range(n - half, n), slice(n - window, n))):
            x = np.arange(sl.start, sl.stop)
            p = np.polyfit(x, xy[sl, d], polyorder)
            out[list(idx), d] = np.polyval(p, list(idx))
    return out


def interpolate_gap(f0: int, f1: int, p0, p1, t0: float, t1: float) -> list[tuple[int, float, float, float]]:
    """Linearly interpolate frames strictly between f0 and f1: (frame, t, x, y)."""
    out = []
    for f in range(f0 + 1, f1):
        a = (f - f0) / (f1 - f0)
        out.append((f, t0 + a * (t1 - t0), p0[0] + a * (p1[0] - p0[0]), p0[1] + a * (p1[1] - p0[1])))
    return out


def _collect(raw: dict) -> dict:
    T = defaultdict(list)
    for f, rows in enumerate(raw["tracks"]):
        for tid, cls, conf, x1, y1, x2, y2, _ in rows:
            T[tid].append((f, cls, conf, (x1, y1, x2, y2)))
    return T


def build_trajectories(raw: dict, reg: dict, cal: dict, params: dict, class_names: dict):
    W, H = raw["meta"]["width"], raw["meta"]["height"]
    t_of = [fr["t_pts"] for fr in raw["frames"]]
    reg_frames = reg["frames"]
    reg_ok = np.array([f["status"] in ("ok", "reference") for f in reg_frames])
    H_reg = [np.array(f["H_reg"]) if f["H_reg"] is not None else None for f in reg_frames]
    H_cal = np.array(cal["H_cal"])
    excl = cal["exclusion_polygons_px"]
    region = Region(cal["roi_polygon_px"], list(excl.values()) if isinstance(excl, dict) else excl)
    mode = cal["contact_point"]
    m = params.get("edge_margin_px", 4)
    max_gap = params["max_interp_gap_frames"]
    window = params["smoothing_window"]
    min_dur = params["min_duration_s"]
    moving_thr = params.get("moving_min_displacement_plane", 0.15)

    raw_out, clean_out = [], []
    counts = Counter()
    smooth_disp = []
    for tid, samples in sorted(_collect(raw).items()):
        frames = np.array([s[0] for s in samples])
        boxes = np.array([s[3] for s in samples], float)
        cls = [class_names[str(s[1])] for s in samples]
        conf = [s[2] for s in samples]
        clipped = (boxes[:, 0] <= m) | (boxes[:, 1] <= m) | (boxes[:, 2] >= W - 1 - m) | (boxes[:, 3] >= H - 1 - m)
        rok = reg_ok[frames]
        ref_pts, plane_pts = {}, {}
        for cm in CONTACT_POINT_MODES:
            img = contact_points(boxes, cm)
            ref = np.full_like(img, np.nan)
            for i, f in enumerate(frames):
                if rok[i]:
                    ref[i] = apply_homography(H_reg[f], img[i:i + 1])[0][0]
            pl = np.full_like(ref, np.nan)
            ok = np.isfinite(ref).all(axis=1)
            if ok.any():
                pl[ok] = apply_homography(H_cal, ref[ok])[0]
            ref_pts[cm], plane_pts[cm] = ref, pl
        in_region = region.contains(ref_pts[mode])
        valid = rok & ~clipped & in_region & np.isfinite(plane_pts[mode]).all(axis=1)
        counts["samples"] += len(frames); counts["valid"] += int(valid.sum())
        counts["invalid_registration"] += int((~rok).sum()); counts["clipped"] += int(clipped.sum())
        counts["outside_region"] += int((rok & ~in_region).sum())

        def r2(a):
            return np.round(a, 5).tolist()
        raw_out.append({"id": int(tid), "frame": frames.tolist(), "t": [round(t_of[f], 4) for f in frames],
                        "cls": cls, "conf": conf, "bbox": np.round(boxes, 1).tolist(),
                        "ref_bottom_center": r2(ref_pts["bottom_center"]), "ref_center": r2(ref_pts["center"]),
                        "plane_bottom_center": r2(plane_pts["bottom_center"]), "plane_center": r2(plane_pts["center"]),
                        "reg_ok": rok.tolist(), "clipped": clipped.tolist(), "in_region": in_region.tolist(),
                        "valid": valid.tolist()})

        # ---- segmentation: walk the observed samples in frame order ----
        segs, cur = [], []
        for i in range(len(frames)):
            if not valid[i]:
                if cur:
                    segs.append(cur); cur = []
                continue
            if cur:
                prev = cur[-1]
                gap = frames[i] - frames[prev] - 1
                gap_reg_ok = gap == 0 or reg_ok[frames[prev] + 1:frames[i]].all()
                if gap > max_gap or not gap_reg_ok:
                    segs.append(cur); cur = []
            cur.append(i)
        if cur:
            segs.append(cur)

        for seg_no, idx in enumerate(segs):
            pts = plane_pts[mode]
            rows = []  # (frame, t, x, y, interpolated, source_index)
            for k, i in enumerate(idx):
                if k:
                    j = idx[k - 1]
                    for f, t, x, y in interpolate_gap(frames[j], frames[i], pts[j], pts[i], t_of[frames[j]], t_of[frames[i]]):
                        rows.append((f, t, x, y, True, None))
                rows.append((int(frames[i]), t_of[frames[i]], pts[i, 0], pts[i, 1], False, i))
            dur = rows[-1][1] - rows[0][1]
            if dur < min_dur:
                counts["segments_dropped_short"] += 1
                continue
            xy = np.array([[r[2], r[3]] for r in rows])
            sm = savgol_smooth(xy, window, 2)
            disp = float(np.max(np.linalg.norm(sm - xy, axis=1)))
            smooth_disp.append(disp)
            net = float(np.linalg.norm(sm[-1] - sm[0]))
            seg_cls = [cls[r[5]] for r in rows if r[5] is not None]
            cc = Counter(seg_cls); major = cc.most_common(1)[0][0]
            seg_conf = [conf[r[5]] for r in rows if r[5] is not None]
            n_interp = sum(r[4] for r in rows)
            clean_out.append({
                "track_id": int(tid), "segment": seg_no, "segment_id": f"{tid}.{seg_no}",
                "frame": [r[0] for r in rows], "t": [round(r[1], 4) for r in rows],
                "x": np.round(sm[:, 0], 5).tolist(), "y": np.round(sm[:, 1], 5).tolist(),
                "x_unsmoothed": np.round(xy[:, 0], 5).tolist(), "y_unsmoothed": np.round(xy[:, 1], 5).tolist(),
                "interpolated": [r[4] for r in rows],
                "conf": [round(conf[r[5]], 4) if r[5] is not None else None for r in rows],
                "class_counts": dict(cc), "class_majority": major,
                "category": "vehicle" if major in VEHICLE_CLASSES else major,
                "quality": {"n_samples": len(rows), "n_observed": len(rows) - n_interp, "n_interpolated": n_interp,
                            "duration_s": round(dur, 3), "mean_conf": round(float(np.mean(seg_conf)), 3),
                            "net_displacement_nu": round(net, 4), "moving": net >= moving_thr,
                            "smoothing_max_shift_nu": round(disp, 5), "class_flips": len(cc) > 1},
                "review_status": "unreviewed",
            })
            counts["segments_kept"] += 1
            counts["segments_moving"] += int(net >= moving_thr)
    report = {"summary": {**counts, "tracks": len(raw_out),
                          "smoothing_max_shift_nu_p50": float(np.median(smooth_disp)) if smooth_disp else None,
                          "smoothing_max_shift_nu_p95": float(np.percentile(smooth_disp, 95)) if smooth_disp else None},
              "params": params, "contact_point": mode}
    return {"tracks": raw_out}, {"segments": clean_out}, report


def compare_contact_points(traj_raw: dict, min_samples: int = 30) -> dict:
    """Compare bottom-centre vs centre on valid samples of longer tracks.

    offset: plane distance between the two estimates for the same box (systematic bias size).
    jitter: RMS of the second difference of plane position per frame (high-frequency noise);
            lower = steadier trajectory for the same vehicle motion.
    """
    offs, jit = [], {m: [] for m in CONTACT_POINT_MODES}
    for tr in traj_raw["tracks"]:
        v = np.array(tr["valid"])
        if v.sum() < min_samples:
            continue
        a = np.array(tr["plane_bottom_center"], float)[v]; b = np.array(tr["plane_center"], float)[v]
        offs.extend(np.linalg.norm(a - b, axis=1).tolist())
        fr = np.array(tr["frame"])[v]
        for name, P in (("bottom_center", a), ("center", b)):
            d2 = np.diff(P, 2, axis=0)
            if len(d2):
                d2 = d2[(np.diff(fr)[:-1] == 1) & (np.diff(fr)[1:] == 1)]
                if len(d2):
                    jit[name].append(float(np.sqrt(np.mean(np.sum(d2 ** 2, axis=1)))))
    return {"offset_nu_p50": float(np.median(offs)), "offset_nu_p95": float(np.percentile(offs, 95)),
            "jitter_rms_nu_per_frame2_median": {k: float(np.median(v)) for k, v in jit.items()}}
