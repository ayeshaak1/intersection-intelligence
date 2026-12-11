"""Road-plane calibration: reference-frame pixels -> normalized road-plane coordinates.

    p_plane ~ H_cal · p_ref          and, for a frame t,   p_plane ~ H_cal · H_reg[t] · p_t

(apply H_reg[t] first, then H_cal). Registration is in registration.py.

[Ours] Manual correspondences, our normalized-DLT fit (src/geometry.py), validation checks,
       contact-point models, ROI handling and the aspect-ratio estimate.

The normalized plane: x along the reference rectangle's first side, y along its second
side, y increasing "down" (same handedness as image/screen coordinates, so a correct H
preserves polygon winding). 1 normalized unit (nu) = the first side's length. It is NOT a
metric unit. Shape is only as good as the stated rectangle/aspect assumption.
"""
from __future__ import annotations

import numpy as np
import shapely

from .geometry import (DegenerateConfigurationError, apply_homography, dlt_homography,
                       preserves_orientation, reprojection_errors)

CONTACT_POINT_MODES = ("bottom_center", "center")


def contact_points(xyxy: np.ndarray, mode: str) -> np.ndarray:
    """Approximate road-contact point of each box in image pixels.

    bottom_center: (cx, y2) — lowest image point; for oblique views it lies near the
                   ground at the vehicle's camera-facing edge (biased toward the camera).
    center:        (cx, cy) — box centre; projects a point ABOVE the road, which a road
                   homography maps too far from the camera (biased away), more for taller vehicles.
    """
    b = np.asarray(xyxy, float).reshape(-1, 4)
    cx = (b[:, 0] + b[:, 2]) / 2
    if mode == "bottom_center":
        return np.stack([cx, b[:, 3]], 1)
    if mode == "center":
        return np.stack([cx, (b[:, 1] + b[:, 3]) / 2], 1)
    raise ValueError(f"unknown contact point mode {mode!r}; use one of {CONTACT_POINT_MODES}")


def fit_calibration(image_pts, plane_pts) -> dict:
    """Fit H_cal from manual correspondences and run the internal checks.

    Raises DegenerateConfigurationError for invalid inputs or an orientation-reversing fit.
    Note: with exactly 4 points the reprojection error is ~0 by construction (8 equations,
    8 unknowns) — it measures nothing; only independent validation can assess accuracy.
    """
    image_pts = np.asarray(image_pts, float); plane_pts = np.asarray(plane_pts, float)
    H = dlt_homography(image_pts, plane_pts)
    if not preserves_orientation(H, image_pts):
        raise DegenerateConfigurationError("calibration reverses orientation (check point order / y-axis direction)")
    err = reprojection_errors(H, image_pts, plane_pts)
    return {"H_cal": H.tolist(), "H_cal_inv": np.linalg.inv(H).tolist(),
            "n_points": len(image_pts), "dof_redundancy": 2 * len(image_pts) - 8,
            "reprojection_error_plane": {"max": float(err.max()), "mean": float(err.mean())}}


def estimate_rectangle_aspect(image_quad, focal_px: float, principal_point) -> tuple[float, float]:
    """Aspect ratio (side2/side1) of a real-world rectangle seen as `image_quad`, for an
    assumed pinhole camera K = [[f,0,cx],[0,f,cy],[0,0,1]] (square pixels, no distortion).

    For H mapping the unit square to the image, H ~ K [r1 r2 t] diag(1, 1/a, 1) with r1, r2
    orthonormal. Hence a = ||K^-1 h2|| / ||K^-1 h1||. Also returns the angle between
    K^-1 h1 and K^-1 h2, which equals 90 deg only if the quad really is a rectangle under
    this K — a consistency check on the assumptions.
    """
    H = dlt_homography(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float), np.asarray(image_quad, float))
    cx, cy = principal_point
    Ki = np.linalg.inv(np.array([[focal_px, 0, cx], [0, focal_px, cy], [0, 0, 1.0]]))
    r1, r2 = Ki @ H[:, 0], Ki @ H[:, 1]
    angle = float(np.degrees(np.arccos(np.clip(r1 @ r2 / (np.linalg.norm(r1) * np.linalg.norm(r2)), -1, 1))))
    return float(np.linalg.norm(r2) / np.linalg.norm(r1)), angle


def mapped_line_angle_deg(H: np.ndarray, p1, p2) -> float:
    """Direction (degrees, in [0, 180)) of the image segment p1->p2 after mapping through H."""
    (a, b), valid = apply_homography(H, np.array([p1, p2], float))
    if not valid.all():
        return float("nan")
    d = b - a
    return float(np.degrees(np.arctan2(d[1], d[0])) % 180.0)


def angle_between_deg(a: float, b: float) -> float:
    """Smallest angle between two undirected line directions given in degrees."""
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def validate_parallel_lines(H: np.ndarray, line_groups: dict, expected: dict | None = None) -> dict:
    """Independent validation: lines that are parallel on the road must stay parallel after H.

    line_groups: {"group": [[[x1,y1],[x2,y2]], ...]}; expected: optional {"group": angle_deg}.
    Reports, per group, the spread of mapped directions (0 = perfectly parallel) and the
    deviation from an expected direction when given.
    """
    out = {}
    for g, lines in line_groups.items():
        angs = [mapped_line_angle_deg(H, p1, p2) for p1, p2 in lines]
        ref = angs[0]
        spread = max(angle_between_deg(a, ref) for a in angs)
        rec = {"angles_deg": [round(a, 2) for a in angs], "max_pairwise_dev_deg": round(float(max(
            angle_between_deg(a, b) for a in angs for b in angs)), 2)}
        if expected and g in expected:
            rec["max_dev_from_expected_deg"] = round(float(max(angle_between_deg(a, expected[g]) for a in angs)), 2)
        out[g] = rec
    return out


def line_through(p, q) -> np.ndarray:
    """Homogeneous line through two image points (cross product of their homogeneous coords)."""
    return np.cross([*p, 1.0], [*q, 1.0])


def vanishing_point(segments) -> tuple[np.ndarray, list[float]]:
    """Least-squares common point of >= 2 image lines that are parallel on the road.

    Each line l (normalised so (a, b) is a unit normal) gives l . v = signed distance of v
    from the line; minimise sum (l_i . v)^2 over homogeneous v with ||v|| = 1 (SVD).
    Returns (vp (x, y), per-line perpendicular distance of the vp in pixels).
    """
    L = np.array([line_through(p, q) for p, q in segments], float)
    L = L / np.linalg.norm(L[:, :2], axis=1, keepdims=True)
    _, _, Vt = np.linalg.svd(L)
    v = Vt[-1]
    if abs(v[2]) < 1e-12:
        raise DegenerateConfigurationError("lines are parallel in the image; vanishing point at infinity")
    vp = v[:2] / v[2]
    return vp, [float(abs(l @ [*vp, 1.0])) for l in L]


def rectifying_homography(focal_px: float, principal_point, horizon_y: float) -> np.ndarray:
    """Image -> fronto-parallel ("bird's-eye") view of the ground plane, up to a similarity.

    Assumptions: pinhole camera K (focal f, principal point c, square pixels, no distortion)
    and zero roll, so the ground plane's horizon is the horizontal image line y = horizon_y.
    The horizon line l = (0, 1, -y_h) is the image of the plane's line at infinity, and the
    plane normal in camera coordinates is n ~ K^T l. Rotating the camera about its x-axis so
    that n becomes the optical axis gives a virtual camera looking straight down; the induced
    image-to-image map is H = K R K^-1 (a pure-rotation homography). A view perpendicular to
    a plane is a similarity of that plane, so angles and length ratios are preserved.
    """
    cx, cy = principal_point
    K = np.array([[focal_px, 0, cx], [0, focal_px, cy], [0, 0, 1.0]])
    n = K.T @ np.array([0.0, 1.0, -horizon_y])
    n = n / np.linalg.norm(n)
    if horizon_y >= cy:
        raise DegenerateConfigurationError("horizon must lie above the principal point for a downward-looking camera")
    theta = np.arctan2(n[1], n[2])                    # rotation about x that maps n -> (0, 0, 1)
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    H = K @ R @ np.linalg.inv(K)
    return H / H[2, 2]


def similarity_from_two_points(src_a, src_b, dst_a, dst_b) -> np.ndarray:
    """2-D similarity (rotation, uniform scale, translation; no reflection) mapping a->a', b->b'.

    Uses complex numbers: z' = s*z + t with s = (b'-a')/(b-a), t = a' - s*a.
    """
    za, zb = complex(*src_a), complex(*src_b)
    wa, wb = complex(*dst_a), complex(*dst_b)
    if abs(zb - za) < 1e-9:
        raise DegenerateConfigurationError("similarity reference points coincide")
    s = (wb - wa) / (zb - za); t = wa - s * za
    return np.array([[s.real, -s.imag, t.real], [s.imag, s.real, t.imag], [0, 0, 1.0]])


def fit_vanishing_point_calibration(cal: dict, image_size) -> dict:
    """Calibration from: manual parallel road lines -> vanishing point -> level horizon;
    assumed focal length; two manual reference points fixing origin, axis and unit.

    p_plane ~ S · H_rect · p_ref   (H_rect: rectification; S: similarity from the 2 points)
    """
    w, h = image_size
    pp = cal.get("principal_point_px") or [w / 2, h / 2]
    vp, dists = vanishing_point(cal["parallel_lines_px"])
    H_rect = rectifying_homography(cal["focal_px"], pp, vp[1])
    (ra, rb), valid = apply_homography(H_rect, np.array(cal["reference_points_px"], float))
    if not valid.all():
        raise DegenerateConfigurationError("reference point beyond the horizon")
    S = similarity_from_two_points(ra, rb, *cal["reference_points_plane"])
    H = S @ H_rect
    H = H / H[2, 2]
    if not preserves_orientation(H, np.array([[0, h - 1], [w - 1, h - 1], [w / 2, h / 2]], float)):
        raise DegenerateConfigurationError("calibration reverses orientation")
    err = reprojection_errors(H, np.array(cal["reference_points_px"], float), np.array(cal["reference_points_plane"], float))
    return {"method": "vanishing_point", "H_cal": H.tolist(), "H_cal_inv": np.linalg.inv(H).tolist(),
            "vanishing_point_px": vp.tolist(), "vanishing_point_line_dist_px": dists,
            "horizon_y_px": float(vp[1]), "focal_px": cal["focal_px"], "principal_point_px": list(pp),
            "reference_point_error_plane": float(err.max()), "dof_redundancy": 0}


class Region:
    """Analysis region in reference-frame pixels: inside ROI and outside all exclusions."""

    def __init__(self, roi_polygon_px: list, exclusion_polygons_px: list | None = None):
        self.roi = shapely.Polygon(roi_polygon_px) if roi_polygon_px else None
        self.excl = [shapely.Polygon(p) for p in (exclusion_polygons_px or [])]
        for g in ([self.roi] if self.roi else []) + self.excl:
            if not g.is_valid:
                raise ValueError(f"invalid polygon: {shapely.is_valid_reason(g)}")
            shapely.prepare(g)

    def contains(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, float).reshape(-1, 2)
        ok = np.isfinite(pts).all(axis=1)
        x, y = np.nan_to_num(pts[:, 0]), np.nan_to_num(pts[:, 1])
        if self.roi is not None:
            ok &= shapely.contains_xy(self.roi, x, y)
        for e in self.excl:
            ok &= ~shapely.contains_xy(e, x, y)
        return ok
