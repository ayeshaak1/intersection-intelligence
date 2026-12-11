"""Phase 0B experiment: do the Gaithersburg tracks contain plausible crossing trajectory pairs?

Image-space feasibility check only (no calibration). A homography maps lines to lines,
so whether two paths intersect is preserved; the interpolated arrival times can shift
slightly because projective maps do not preserve length ratios along a line.

Usage:
    .venv/Scripts/python.exe experiments/phase0b_crossing_feasibility.py \
        runs/phase0/gaith_640/tracks.json data/raw/gaithersburg_1080p.webm --out runs/phase0b
"""
import argparse
import itertools
import json
import pathlib

import cv2
import numpy as np
from shapely.geometry import LineString, Point

W, H = 1920, 1080
ROI_MIN_Y = 610          # image rows above this (far band) are unreliable (see Phase 0)
EDGE_PX = 6              # samples whose box bottom touches the frame edge are clipped
MIN_SAMPLES_S = 1.0      # minimum track duration (s)
MIN_TRAVEL_PX = 200      # minimum straight-line travel
MAX_GAP_S = 10.0         # default window; override with --max-gap


ENDPOINT_EXCLUDE_S = 0.5  # ignore intersections this close to a track's first/last sample (start/end jitter)
HEADING_WINDOW_S = 0.5    # heading measured over +/- this window, not between adjacent samples


def load_tracks(path, fps, roi_min_y):
    raw = json.load(open(path))
    tracks = {}
    for tid, pts in raw.items():
        # (frame, x, y_bottom, cls, conf) -> keep unclipped samples inside the ROI
        pts = [p for p in pts if p[2] < H - EDGE_PX and EDGE_PX < p[1] < W - EDGE_PX and p[2] >= roi_min_y]
        if len(pts) < MIN_SAMPLES_S * fps:
            continue
        xy = np.array([[p[1], p[2]] for p in pts])
        if np.linalg.norm(xy[-1] - xy[0]) < MIN_TRAVEL_PX:
            continue
        t = np.array([p[0] / fps for p in pts])
        # light smoothing (5-sample moving average) to suppress box jitter before intersecting
        k = 5
        sm = np.vstack([np.convolve(xy[:, i], np.ones(k) / k, mode="valid") for i in range(2)]).T
        tracks[int(tid)] = {"t": t[k // 2: len(t) - k // 2], "xy": sm, "cls": [p[3] for p in pts]}
    return tracks


def arrival_time(track, point):
    """Interpolate the time at which a track reaches the point nearest `point` on its path."""
    line = LineString(track["xy"])
    s = line.project(Point(point))                       # arc length to the crossing
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(track["xy"], axis=0), axis=1))]
    return float(np.interp(s, seg, track["t"]))          # linear in arc length within a segment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tracks"); ap.add_argument("video"); ap.add_argument("--out", required=True)
    ap.add_argument("--max-gap", type=float, default=MAX_GAP_S)
    ap.add_argument("--roi-min-y", type=float, default=ROI_MIN_Y)
    ap.add_argument("--crop-top", type=int, default=450, help="evidence image crop (rows)")
    ap.add_argument("--fps", type=float, default=0, help="override video fps (tracks' time base)")
    ap.add_argument("--registration", default="", help="per-frame 3x3 homographies to reference frame")
    ap.add_argument("--n-evidence", type=int, default=4)
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(a.video); fps = a.fps or cap.get(cv2.CAP_PROP_FPS)

    tracks = load_tracks(a.tracks, fps, a.roi_min_y)
    print(f"tracks passing filters: {len(tracks)}")
    events = []
    for (ia, A), (ib, B) in itertools.combinations(tracks.items(), 2):
        la, lb = LineString(A["xy"]), LineString(B["xy"])
        inter = la.intersection(lb)
        if inter.is_empty or inter.geom_type not in ("Point", "MultiPoint"):
            continue  # no crossing, or collinear overlap (handled properly in Phase 2)
        pts = [inter] if inter.geom_type == "Point" else list(inter.geoms)
        p = pts[0]  # first intersection only; duplicates handled in Phase 2
        ta, tb = arrival_time(A, (p.x, p.y)), arrival_time(B, (p.x, p.y))
        # reject intersections produced by start/end jitter
        if min(ta - A["t"][0], A["t"][-1] - ta, tb - B["t"][0], B["t"][-1] - tb) < ENDPOINT_EXCLUDE_S:
            continue

        # crossing angle between headings measured over a +/- window (robust to box jitter)
        def heading(tr, t):
            i0 = int(np.searchsorted(tr["t"], t - HEADING_WINDOW_S))
            i1 = int(np.clip(np.searchsorted(tr["t"], t + HEADING_WINDOW_S), 0, len(tr["t"]) - 1))
            d = tr["xy"][i1] - tr["xy"][i0]; return d / (np.linalg.norm(d) + 1e-9)
        ang = float(np.degrees(np.arccos(np.clip(abs(heading(A, ta) @ heading(B, tb)), 0, 1))))
        gap = abs(ta - tb)
        if gap <= a.max_gap:
            events.append({"a": ia, "b": ib, "point_px": [round(p.x, 1), round(p.y, 1)],
                           "t_a": round(ta, 3), "t_b": round(tb, 3), "gap_s": round(gap, 3),
                           "angle_deg": round(ang, 1), "n_intersections": len(pts)})
    events.sort(key=lambda e: e["gap_s"])
    print(f"crossing candidates with gap <= {a.max_gap}s: {len(events)}  "
          f"(angle >= 30 deg: {sum(e['angle_deg'] >= 30 for e in events)})")
    for e in events[:15]:
        print(e)
    (out / "crossing_candidates.json").write_text(json.dumps(events, indent=2))

    # Optional per-frame registration (frame -> reference frame) for drifting cameras
    reg = json.load(open(a.registration)) if a.registration else None

    # Evidence images for the best few candidates with a real crossing angle
    for n, e in enumerate([e for e in events if e["angle_deg"] >= 30][:a.n_evidence]):
        A, B = tracks[e["a"]], tracks[e["b"]]
        panels = []
        for t_hit, me, col in ((e["t_a"], e["a"], (56, 189, 248)), (e["t_b"], e["b"], (36, 191, 251))):
            fi = int(round(t_hit * fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi); _, fr = cap.read()
            if reg:  # warp the frame into reference coordinates so it lines up with the tracks
                fr = cv2.warpPerspective(fr, np.array(reg[min(fi, len(reg) - 1)]), (W, H))
            for tr, c in ((A, (248, 189, 56)), (B, (36, 191, 251))):
                cv2.polylines(fr, [tr["xy"].astype(np.int32)], False, c, 3)
            cv2.circle(fr, tuple(int(v) for v in e["point_px"]), 12, (113, 113, 248), 3)
            cv2.putText(fr, f"t={t_hit:.2f}s  track {me} at crossing", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
            crop = fr[a.crop_top:H]
            panels.append(cv2.resize(crop, (960, int(960 * crop.shape[0] / W))))
        sheet = np.vstack(panels)
        cv2.putText(sheet, f"tracks {e['a']} (blue) x {e['b']} (amber): gap={e['gap_s']:.2f}s angle={e['angle_deg']:.0f}deg",
                    (20, sheet.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imwrite(str(out / f"candidate_{n}_{e['a']}_{e['b']}.jpg"), sheet)


if __name__ == "__main__":
    main()
