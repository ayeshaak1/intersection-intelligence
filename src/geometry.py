"""Planar projective geometry helpers shared by registration and calibration.  [Ours]

Homogeneous coordinates: a 2-D point (x, y) is represented as (x, y, 1); any non-zero
multiple (wx, wy, w) is the same point. A homography H (3x3, defined up to scale -> 8 DOF)
maps p' ~ H p. Dividing by the third coordinate returns to 2-D ("dehomogenising").

Normalized DLT (Hartley & Zisserman, Alg. 4.2) is a published algorithm; this file is our
implementation of it, tested against OpenCV's findHomography.
"""
from __future__ import annotations

import itertools

import numpy as np


class DegenerateConfigurationError(ValueError):
    """Raised when point correspondences cannot determine a unique homography."""


def to_homogeneous(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    return np.hstack([pts, np.ones((len(pts), 1))])


def apply_homography(H: np.ndarray, pts: np.ndarray, min_w: float = 1e-9) -> tuple[np.ndarray, np.ndarray]:
    """Map (N, 2) points through H. Returns (mapped (N, 2), valid mask (N,)).

    A point is invalid if its homogeneous w is ~0 (it maps to infinity: it lies on the
    image of the line at infinity, e.g. the horizon) or if w's sign differs from the
    majority (it lies on the other side of that line, i.e. "behind" the plane's horizon).
    Invalid points are returned as NaN rather than silently wrong numbers.
    """
    ph = to_homogeneous(pts) @ np.asarray(H, dtype=float).T
    w = ph[:, 2]
    valid = np.abs(w) > min_w
    if valid.any():
        sign = np.sign(np.median(w[valid]))
        valid &= np.sign(w) == sign
    out = np.full((len(ph), 2), np.nan)
    out[valid] = ph[valid, :2] / w[valid, None]
    return out, valid


def compose(*Hs: np.ndarray) -> np.ndarray:
    """compose(A, B, C) = A @ B @ C, i.e. apply C first, then B, then A. Normalised so H[2,2] = 1."""
    H = np.eye(3)
    for M in Hs:
        H = H @ np.asarray(M, dtype=float)
    return H / H[2, 2] if abs(H[2, 2]) > 1e-12 else H


def _triangle_area(a, b, c) -> float:
    return 0.5 * abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def check_correspondences(src: np.ndarray, dst: np.ndarray, min_area_frac: float = 1e-3) -> None:
    """Validate point correspondences before solving; raise DegenerateConfigurationError.

    Rules: >= 4 pairs; finite values; equal counts; no duplicate points; and at least one
    subset of 4 points with no 3 (nearly) collinear in BOTH sets — otherwise the 8 DOF of
    H are not constrained. "Nearly collinear" = triangle area below min_area_frac of the
    bounding-box area (scale-invariant tolerance).
    """
    src = np.asarray(src, dtype=float); dst = np.asarray(dst, dtype=float)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2:
        raise DegenerateConfigurationError(f"expected matching (N,2) arrays, got {src.shape} and {dst.shape}")
    if len(src) < 4:
        raise DegenerateConfigurationError(f"need >= 4 correspondences, got {len(src)}")
    if not (np.isfinite(src).all() and np.isfinite(dst).all()):
        raise DegenerateConfigurationError("non-finite coordinates")
    for P, name in ((src, "source"), (dst, "destination")):
        if len(np.unique(np.round(P, 9), axis=0)) < len(P):
            raise DegenerateConfigurationError(f"duplicate {name} points")

    def general_position(quad_idx, P):
        span = np.ptp(P, axis=0); bbox = max(span[0] * span[1], 1e-12)
        return all(_triangle_area(*P[list(t)]) > min_area_frac * bbox for t in itertools.combinations(quad_idx, 3))

    if not any(general_position(q, src) and general_position(q, dst)
               for q in itertools.combinations(range(len(src)), 4)):
        raise DegenerateConfigurationError("no 4 points in general position (3 or more are collinear)")


def _normalising_transform(P: np.ndarray) -> np.ndarray:
    """Similarity T with T·P centred at the origin and mean distance sqrt(2) (Hartley)."""
    c = P.mean(axis=0)
    d = np.linalg.norm(P - c, axis=1).mean()
    s = np.sqrt(2) / d
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])


def dlt_homography(src: np.ndarray, dst: np.ndarray, max_cond: float = 1e7) -> np.ndarray:
    """Estimate H with dst ~ H src from >= 4 correspondences (least squares for N > 4).

    Each pair (x, y) -> (u, v) gives two linear equations in the 9 entries h of H:
        [-x, -y, -1,  0,  0,  0, u*x, u*y, u] . h = 0
        [ 0,  0,  0, -x, -y, -1, v*x, v*y, v] . h = 0
    Stack into A (2N x 9); h is the right singular vector of A with the smallest singular
    value (minimises ||A h|| subject to ||h|| = 1). Points are first normalised (Hartley)
    so that A is well conditioned; the result is de-normalised: H = T_dst^-1 Hn T_src.
    Complexity: O(N) to build A, SVD of a 2N x 9 matrix is O(N) for fixed width.
    """
    src = np.asarray(src, dtype=float); dst = np.asarray(dst, dtype=float)
    check_correspondences(src, dst)
    Ts, Td = _normalising_transform(src), _normalising_transform(dst)
    s = (to_homogeneous(src) @ Ts.T)[:, :2]
    d = (to_homogeneous(dst) @ Td.T)[:, :2]
    rows = []
    for (x, y), (u, v) in zip(s, d):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    A = np.asarray(rows)
    _, S, Vt = np.linalg.svd(A)
    # A unique solution needs a 1-D null space: the 8th singular value must be clearly non-zero.
    if S[7] < 1e-12 or S[0] / S[7] > max_cond:
        raise DegenerateConfigurationError(f"ill-conditioned system (singular values {S[-2]:.2e}, {S[-1]:.2e})")
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    if abs(H[2, 2]) < 1e-12:
        raise DegenerateConfigurationError("H[2,2] ~ 0; cannot normalise")
    H = H / H[2, 2]
    if abs(np.linalg.det(H)) < 1e-12:
        raise DegenerateConfigurationError("singular homography")
    return H


def reprojection_errors(H: np.ndarray, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Euclidean distance between H·src and dst, per point (in dst units)."""
    mapped, valid = apply_homography(H, src)
    err = np.linalg.norm(mapped - np.asarray(dst, dtype=float), axis=1)
    err[~valid] = np.inf
    return err


def preserves_orientation(H: np.ndarray, pts: np.ndarray) -> bool:
    """True if H keeps the winding order of a polygon (no reflection / fold-over)."""
    mapped, valid = apply_homography(H, pts)
    if not valid.all():
        return False

    def signed_area(P):
        x, y = P[:, 0], P[:, 1]
        return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)

    return np.sign(signed_area(np.asarray(pts, float))) == np.sign(signed_area(mapped))
