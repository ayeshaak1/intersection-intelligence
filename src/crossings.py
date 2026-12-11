"""Crossing analysis on cleaned road-plane trajectory segments.  [Ours]

A *crossing event* is a point where the paths of two different road users intersect.
For each such point we report when each user reached it (interpolated in time) and the
absolute difference of those times: the observed point-arrival time gap. This is NOT
post-encroachment time, time-to-collision or any safety measure; units are seconds and
normalized road-plane units (nu), never metres.

Algorithm (per pair of moving segments from different tracks):
  1. Cheap rejection: bounding boxes must overlap.
  2. Exact intersection of every piece of path A with every piece of path B (vectorized):
         p + u r = q + v s     (pieces p->p+r and q->q+s)
         d = r x s;   u = (q-p) x s / d;   v = (q-p) x r / d
     A proper crossing has |d| > eps and u, v in [0, 1). Half-open intervals stop a
     crossing exactly at a shared vertex from being counted twice.
     |d| <= eps means parallel pieces; if also (q-p) x r ~ 0 they are collinear and may
     overlap. That is not a single crossing point (e.g. same-lane following), so it is
     counted as `overlaps` and not reported.
  3. Arrival times come straight from the piece parameters: t = t_i + u (t_{i+1} - t_i).
     Every intersection is kept, so a pair can produce several events.
  4. Filters (heuristics, configurable): both arrivals at least `endpoint_exclusion_s`
     from segment ends (start/end artefacts, "touching" endpoints); crossing angle >=
     `min_angle_deg`; gap <= `max_gap_s`.
  5. Deduplication: candidates of the same pair within `dedup_nu` in space AND
     `dedup_s` in both arrival times are one physical crossing (jitter can make paths
     cross 2-3 times in a few centimetres); the earliest is kept, the count is recorded.

Complexity: O(P * n * m) for P candidate pairs with n, m samples; the bounding-box test
removes most pairs. ~1-2 s for Villahermosa (173 moving segments).
"""
from __future__ import annotations

import itertools

import numpy as np

DEFAULTS = {"min_angle_deg": 30.0, "endpoint_exclusion_s": 0.5, "heading_window_s": 0.5,
            "dedup_nu": 0.05, "dedup_s": 0.5, "max_gap_s": 30.0, "moving_only": True}
EPS = 1e-12


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def piece_intersections(A: np.ndarray, B: np.ndarray):
    """All proper intersections between polylines A (n,2) and B (m,2).

    Returns (i, u, j, v, n_overlap): piece indices and parameters of each crossing, and
    the number of collinear-overlapping piece pairs (reported, not treated as crossings).
    """
    p, r = A[:-1], np.diff(A, axis=0)
    q, s = B[:-1], np.diff(B, axis=0)
    qp = q[None, :, :] - p[:, None, :]                      # (n-1, m-1, 2)
    d = _cross(r[:, None, :], s[None, :, :])                # r x s
    num_u, num_v = _cross(qp, s[None, :, :]), _cross(qp, r[:, None, :])
    proper = np.abs(d) > EPS
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.where(proper, num_u / d, np.nan)
        v = np.where(proper, num_v / d, np.nan)
    hit = proper & (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
    collinear = ~proper & (np.abs(num_v) <= EPS)
    # collinear pieces overlap if their 1-D projections onto r overlap
    n_overlap = 0
    if collinear.any():
        for i, j in zip(*np.nonzero(collinear)):
            rr = r[i] @ r[i]
            if rr <= EPS:
                continue                                    # zero-length piece (stationary sample)
            t0 = (q[j] - p[i]) @ r[i] / rr; t1 = (q[j] + s[j] - p[i]) @ r[i] / rr
            if max(min(t0, t1), 0) < min(max(t0, t1), 1):
                n_overlap += 1
    i, j = np.nonzero(hit)
    return i, u[i, j], j, v[i, j], n_overlap


def heading(xy: np.ndarray, t: np.ndarray, tq: float, window: float):
    """Unit direction of travel around time tq from the displacement over [tq-w, tq+w]
    (clipped to the segment). None if the user barely moved (direction undefined)."""
    i0 = int(np.searchsorted(t, tq - window)); i1 = int(min(np.searchsorted(t, tq + window), len(t) - 1))
    dvec = xy[i1] - xy[i0]; n = float(np.linalg.norm(dvec))
    return dvec / n if n > 1e-9 else None


def crossing_angle_deg(h1, h2) -> float:
    """Angle between two paths as undirected lines, in [0, 90] degrees."""
    return float(np.degrees(np.arccos(np.clip(abs(float(h1 @ h2)), 0.0, 1.0))))


def _arrays(seg):
    return np.c_[seg["x"], seg["y"]].astype(float), np.asarray(seg["t"], float)


def pair_crossings(A: dict, B: dict, p: dict) -> tuple[list[dict], dict]:
    xa, ta = _arrays(A); xb, tb = _arrays(B)
    stats = {"raw_points": 0, "overlaps": 0, "endpoint": 0, "no_heading": 0, "angle": 0, "gap": 0, "merged": 0}
    if len(xa) < 2 or len(xb) < 2:
        return [], stats
    if (xa.max(0) < xb.min(0)).any() or (xb.max(0) < xa.min(0)).any():
        return [], stats
    i, u, j, v, n_ov = piece_intersections(xa, xb)
    stats["raw_points"] = len(i); stats["overlaps"] = n_ov
    cands = []
    for ii, uu, jj, vv in zip(i, u, j, v):
        pt = xa[ii] + uu * (xa[ii + 1] - xa[ii])
        t1 = ta[ii] + uu * (ta[ii + 1] - ta[ii]); t2 = tb[jj] + vv * (tb[jj + 1] - tb[jj])
        e = p["endpoint_exclusion_s"]
        if min(t1 - ta[0], ta[-1] - t1, t2 - tb[0], tb[-1] - t2) < e:
            stats["endpoint"] += 1; continue
        h1 = heading(xa, ta, t1, p["heading_window_s"]); h2 = heading(xb, tb, t2, p["heading_window_s"])
        if h1 is None or h2 is None:
            stats["no_heading"] += 1; continue
        cands.append({"point_nu": pt, "t_a": float(t1), "t_b": float(t2), "angle_deg": crossing_angle_deg(h1, h2),
                      "piece_a": int(ii), "piece_b": int(jj)})
    merged = []
    for c in sorted(cands, key=lambda c: c["t_a"]):
        m = next((k for k in merged if np.linalg.norm(c["point_nu"] - k["point_nu"]) < p["dedup_nu"]
                  and abs(c["t_a"] - k["t_a"]) < p["dedup_s"] and abs(c["t_b"] - k["t_b"]) < p["dedup_s"]), None)
        if m is not None:
            m["n_merged"] += 1; stats["merged"] += 1; continue
        merged.append({**c, "n_merged": 1})
    out = []
    for c in merged:
        gap = abs(c["t_a"] - c["t_b"])
        if c["angle_deg"] < p["min_angle_deg"]:
            stats["angle"] += 1; continue
        if gap > p["max_gap_s"]:
            stats["gap"] += 1; continue
        out.append({**c, "gap_s": gap})
    return out, stats


def find_crossings(segments: list[dict], params: dict | None = None, review: dict | None = None) -> dict:
    """All crossing events between segments of different tracks. Inputs are not modified."""
    p = {**DEFAULTS, **(params or {})}
    review = review or {}
    segs = [s for s in segments if (s["quality"]["moving"] or not p["moving_only"])]
    events, totals = [], {}
    for A, B in itertools.combinations(segs, 2):
        if A["track_id"] == B["track_id"]:
            continue                                        # same user: no identity stitching / self-crossing
        found, st = pair_crossings(A, B, p)
        for k, val in st.items():
            totals[k] = totals.get(k, 0) + val
        for c in found:
            first = "a" if c["t_a"] <= c["t_b"] else "b"
            ra = review.get(str(A["track_id"]), {}).get("status", "unreviewed")
            rb = review.get(str(B["track_id"]), {}).get("status", "unreviewed")
            events.append({
                "segment_a": A["segment_id"], "segment_b": B["segment_id"],
                "track_a": A["track_id"], "track_b": B["track_id"],
                "category_a": A["category"], "category_b": B["category"],
                "point_nu": [round(float(c["point_nu"][0]), 4), round(float(c["point_nu"][1]), 4)],
                "t_a": round(c["t_a"], 4), "t_b": round(c["t_b"], 4), "gap_s": round(c["gap_s"], 4),
                "first": first, "angle_deg": round(c["angle_deg"], 1), "n_merged": c["n_merged"],
                "review": {"track_a": ra, "track_b": rb,
                           "both_tracks_verified": ra == "verified_continuous" and rb == "verified_continuous"},
            })
    events.sort(key=lambda e: (not e["review"]["both_tracks_verified"], min(e["t_a"], e["t_b"])))
    for k, e in enumerate(events):
        e["event_id"] = f"E{k + 1:03d}"
    return {"params": p, "events": events, "diagnostics": totals,
            "n_segments_considered": len(segs)}
