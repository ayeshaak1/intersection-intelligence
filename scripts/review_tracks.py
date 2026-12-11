"""Visual evidence for manual review (Phase 1).  [Ours]

Outputs (outputs/<scene>/review/):
  candidate_<a>_x_<b>.mp4      annotated clip around each candidate crossing
  candidate_<a>_x_<b>_sheet.jpg contact sheet (every 10th frame, cropped) of the same clip
  filmstrip_<id>.jpg           crops of one track every 0.5 s (identity continuity review)
  appearance.json              HSV-histogram consistency per reviewed track (automated aid)
  birdseye.jpg                 reference frame rectified into the road plane + cleaned trajectories
  raw_vs_clean.jpg             unsmoothed vs smoothed plane paths for the focus tracks
  registration_check_<f>.jpg   reference / warped-frame blend with landmarks

Drawing rules: a track is drawn only at frames where it has a sample; interpolated samples
are drawn as hollow squares; nothing is drawn before a track starts or after it ends.

Usage: .venv/Scripts/python.exe scripts/review_tracks.py configs/villahermosa.json
"""
import json
import pathlib
import sys
from collections import defaultdict

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.config import load_config, read_json, write_json
from src.geometry import apply_homography

BLUE, AMBER, RED, GREEN, GREY, WHITE = (248, 189, 56), (36, 191, 251), (113, 113, 248), (128, 222, 74), (150, 150, 150), (255, 255, 255)
CANDIDATES = [(12, 586), (12, 66), (12, 64)]


def load(cfg):
    o = cfg["_out"]
    return (read_json(o / "raw_tracking.json"), read_json(o / "registration.json"), read_json(o / "calibration.json"),
            read_json(o / "trajectories_clean.json")["segments"], read_json(o / "phase1_crossing_check.json"))


def index_raw(raw):
    T = defaultdict(dict)
    for f, rows in enumerate(raw["tracks"]):
        for tid, cls, conf, x1, y1, x2, y2, _ in rows:
            T[tid][f] = (cls, conf, (x1, y1, x2, y2))
    return T


def plane_to_image(cal, reg, f, pts):
    """Inverse chain for drawing: p_t ~ H_reg[t]^-1 · H_cal^-1 · p_plane (None if registration failed)."""
    H = reg["frames"][f]["H_reg"]
    if H is None:
        return None
    Hi = np.linalg.inv(np.array(H)) @ np.array(cal["H_cal_inv"])
    return apply_homography(Hi, np.asarray(pts, float).reshape(-1, 2))[0]


def frames_iter(video, f0, f1):
    cap = cv2.VideoCapture(video); cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    for f in range(f0, f1 + 1):
        ok, fr = cap.read()
        if not ok:
            break
        yield f, fr
    cap.release()


def draw_box(img, box, color, label, thick=2):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
    cv2.putText(img, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def candidate_clips(cfg, raw, reg, cal, segs, check, out):
    T = index_raw(raw); fps = raw["meta"]["fps"]; t_of = [x["t_pts"] for x in raw["frames"]]
    nominal = [c for c in check if c["contact_point"] == cfg["calibration"]["contact_point"] and c["focal"] == "nominal" and c["smoothed"]][0]
    seg_by_track = defaultdict(list)
    for s in segs:
        seg_by_track[s["track_id"]].append(s)
    for a, b in CANDIDATES:
        ev = [e for e in nominal["focus"] if {e["ta_id"], e["tb_id"]} == {a, b}][0]
        ta, tb = (ev["t_a"], ev["t_b"]) if ev["ta_id"] == a else (ev["t_b"], ev["t_a"])
        f0 = max(0, int((min(ta, tb) - 2.0) * fps)); f1 = min(len(t_of) - 1, int((max(ta, tb) + 2.0) * fps))
        clean_pts = {}
        for tid in (a, b):
            for s in seg_by_track[tid]:
                for f, x, y, it in zip(s["frame"], s["x"], s["y"], s["interpolated"]):
                    clean_pts[(tid, f)] = (x, y, it)
        name = f"candidate_{a}_x_{b}"
        vw = cv2.VideoWriter(str(out / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1920, 1080))
        sheet = []
        # crop window around the crossing point (reference coords ~ current coords; drift is small)
        cp_ref = apply_homography(np.array(cal["H_cal_inv"]), np.array([ev["point_nu"]]))[0][0]
        cx, cy = int(cp_ref[0]), int(cp_ref[1])
        for f, fr in frames_iter(cfg["_video_path"], f0, f1):
            img = fr.copy()
            for tid, rec in T.items():                         # neighbours in grey (only observed frames)
                if tid in (a, b) or f not in rec:
                    continue
                bx = rec[f][2]
                if abs((bx[0] + bx[2]) / 2 - cx) < 260 and abs((bx[1] + bx[3]) / 2 - cy) < 180:
                    draw_box(img, bx, GREY, str(tid), 1)
            for tid, col in ((a, BLUE), (b, AMBER)):
                if f in T[tid]:                                 # observed raw box this frame
                    cls, conf, bx = T[tid][f]
                    draw_box(img, bx, col, f"id {tid} c{conf:.2f}")
                    cxb = (bx[0] + bx[2]) / 2
                    cv2.circle(img, (int(cxb), int((bx[1] + bx[3]) / 2)), 4, col, -1)        # centre (used)
                    cv2.circle(img, (int(cxb), int(bx[3])), 4, col, 1)                         # bottom-centre
                if (tid, f) in clean_pts:                       # cleaned sample projected back into this frame
                    x, y, it = clean_pts[(tid, f)]
                    p = plane_to_image(cal, reg, f, [(x, y)])
                    if p is not None and np.isfinite(p).all():
                        q = tuple(int(v) for v in p[0])
                        if it:
                            cv2.rectangle(img, (q[0] - 5, q[1] - 5), (q[0] + 5, q[1] + 5), GREEN, 1)
                        else:
                            cv2.drawMarker(img, q, GREEN, cv2.MARKER_CROSS, 10, 1)
            pc = plane_to_image(cal, reg, f, [ev["point_nu"]])
            if pc is not None:
                cv2.drawMarker(img, tuple(int(v) for v in pc[0]), RED, cv2.MARKER_TILTED_CROSS, 22, 2)
            st = reg["frames"][f]["status"]
            cv2.putText(img, f"frame {f}  t={t_of[f]:.3f}s  reg={st}  arrivals: {a}@{ta:.2f}s {b}@{tb:.2f}s gap={ev['gap_s']:.2f}s",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, WHITE, 2, cv2.LINE_AA)
            cv2.putText(img, "filled dot = box centre (used), ring = bottom-centre, green + = cleaned sample, green square = interpolated, red X = crossing point",
                        (20, 1065), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)
            vw.write(img)
            if (f - f0) % 10 == 0:
                crop = img[max(0, cy - 180):cy + 180, max(0, cx - 260):cx + 260]
                cv2.putText(crop, f"t={t_of[f]:.2f}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)
                sheet.append(cv2.resize(crop, (390, 270)))
        vw.release()
        rows = [np.hstack(sheet[i:i + 5] + [np.zeros_like(sheet[0])] * (5 - len(sheet[i:i + 5]))) for i in range(0, len(sheet), 5)]
        cv2.imwrite(str(out / f"{name}_sheet.jpg"), np.vstack(rows))
        print("wrote", name, f"frames {f0}-{f1}")


def hsv_hist(crop):
    h = cv2.calcHist([cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)], [0, 1], None, [18, 8], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


def filmstrips(cfg, raw, ids, out, step=15):
    T = index_raw(raw); t_of = [x["t_pts"] for x in raw["frames"]]
    want = defaultdict(list)
    for tid in ids:
        fs = sorted(T[tid]); want_frames = fs[::step] + ([fs[-1]] if fs[-1] not in fs[::step] else [])
        for f in want_frames:
            want[f].append(tid)
    crops = defaultdict(list); hists = defaultdict(list)
    cap = cv2.VideoCapture(cfg["_video_path"]); f = 0
    every5 = {(tid, ff) for tid in ids for ff in sorted(T[tid])[::5]}
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        for tid in ids:
            if (tid, f) in every5:
                x1, y1, x2, y2 = map(int, T[tid][f][2])
                c = fr[max(0, y1):y2, max(0, x1):x2]
                if c.size:
                    hists[tid].append((f, hsv_hist(c)))
        for tid in want.get(f, []):
            cls, conf, (x1, y1, x2, y2) = T[tid][f]
            w, h = x2 - x1, y2 - y1; pad = int(max(w, h) * 0.8)
            c = fr[max(0, int(y1) - pad):int(y2) + pad, max(0, int(x1) - pad):int(x2) + pad].copy()
            cv2.rectangle(c, (int(x1) - max(0, int(x1) - pad), int(y1) - max(0, int(y1) - pad)),
                          (int(x2) - max(0, int(x1) - pad), int(y2) - max(0, int(y1) - pad)), AMBER, 1)
            c = cv2.resize(c, (160, 160))
            cv2.putText(c, f"{t_of[f]:.1f}s c{conf:.2f}", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, WHITE, 1)
            crops[tid].append(c)
        f += 1
    cap.release()
    appearance = {}
    for tid in ids:
        cs = crops[tid]
        rows = [np.hstack(cs[i:i + 10] + [np.zeros_like(cs[0])] * (10 - len(cs[i:i + 10]))) for i in range(0, len(cs), 10)]
        img = np.vstack(rows)
        bar = np.zeros((26, img.shape[1], 3), np.uint8)
        cv2.putText(bar, f"track {tid}: frames {min(T[tid])}-{max(T[tid])}, crop every {step} frames", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1)
        cv2.imwrite(str(out / f"filmstrip_{tid}.jpg"), np.vstack([bar, img]))
        H = np.array([h for _, h in hists[tid]])
        med = np.median(H, axis=0)
        corr = [float(cv2.compareHist(h.astype(np.float32), med.astype(np.float32), cv2.HISTCMP_CORREL)) for h in H]
        cons = [float(cv2.compareHist(H[i].astype(np.float32), H[i + 1].astype(np.float32), cv2.HISTCMP_CORREL)) for i in range(len(H) - 1)]
        appearance[str(tid)] = {"n": len(H), "corr_to_median_min": round(min(corr), 3), "corr_to_median_p10": round(float(np.percentile(corr, 10)), 3),
                                "consecutive_min": round(min(cons), 3) if cons else None,
                                "lowest_consecutive_at_frame": int(hists[tid][int(np.argmin(cons)) + 1][0]) if cons else None}
    write_json(out / "appearance.json", appearance, indent=2)
    return appearance


def birdseye(cfg, cal, segs, check, out, px_per_nu=160):
    H = np.array(cal["H_cal"]); ref = cv2.imread(str(cfg["_out"] / "reference_frame.png"))
    roi = np.array(cal["roi_polygon_px"], float)
    corners = apply_homography(H, roi)[0]
    lo = np.floor(np.nanmin(corners, 0)) - 0.2; hi = np.ceil(np.nanmax(corners, 0)) + 0.2
    S = np.array([[px_per_nu, 0, -lo[0] * px_per_nu], [0, px_per_nu, -lo[1] * px_per_nu], [0, 0, 1]])
    size = (int((hi[0] - lo[0]) * px_per_nu), int((hi[1] - lo[1]) * px_per_nu))
    mask = np.zeros(ref.shape[:2], np.uint8); cv2.fillPoly(mask, [roi.astype(np.int32)], 255)
    bg = cv2.warpPerspective(cv2.bitwise_and(ref, ref, mask=mask), S @ H, size)
    bg = (bg * 0.55).astype(np.uint8)
    for name, poly in cal["exclusion_polygons_px"].items():
        p = apply_homography(S @ H, np.array(poly, float))[0]
        cv2.polylines(bg, [p.astype(np.int32)], True, (60, 60, 200), 2)
    rng = np.random.default_rng(0)
    focus = {12: BLUE, 586: AMBER, 66: AMBER, 64: AMBER}
    for s in segs:
        if not s["quality"]["moving"]:
            continue
        pts = apply_homography(S, np.c_[s["x"], s["y"]])[0].astype(np.int32)
        col = focus.get(s["track_id"], tuple(int(c) for c in rng.integers(90, 200, 3)))
        cv2.polylines(bg, [pts], False, col, 3 if s["track_id"] in focus else 1, cv2.LINE_AA)
    nominal = [c for c in check if c["contact_point"] == cfg["calibration"]["contact_point"] and c["focal"] == "nominal" and c["smoothed"]][0]
    for e in nominal["focus"]:
        q = apply_homography(S, np.array([e["point_nu"]]))[0][0].astype(int)
        cv2.drawMarker(bg, tuple(q), RED, cv2.MARKER_TILTED_CROSS, 18, 2)
        cv2.putText(bg, f"{e['a']}x{e['b']} gap {e['gap_s']:.2f}s", (q[0] + 8, q[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)
    cv2.putText(bg, "Bird's-eye (normalized road plane, NOT metric). Grid = 1 nu. Red outlines = excluded below-grade roadways.",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1)
    for gx in np.arange(np.ceil(lo[0]), hi[0]):
        X = int((gx - lo[0]) * px_per_nu); cv2.line(bg, (X, 30), (X, size[1]), (70, 70, 70), 1)
    for gy in np.arange(np.ceil(lo[1]), hi[1]):
        Y = int((gy - lo[1]) * px_per_nu); cv2.line(bg, (0, Y), (size[0], Y), (70, 70, 70), 1)
    cv2.imwrite(str(out / "birdseye.jpg"), bg)
    print("wrote birdseye", size)
    return S, lo


def raw_vs_clean(segs, out, ids=(12, 586, 66, 64), px=900):
    sel = [s for s in segs if s["track_id"] in ids and s["quality"]["moving"]]
    allp = np.vstack([np.c_[s["x_unsmoothed"], s["y_unsmoothed"]] for s in sel])
    lo, hi = allp.min(0) - 0.05, allp.max(0) + 0.05; k = px / max(hi - lo)
    img = np.full((int((hi[1] - lo[1]) * k) + 40, int((hi[0] - lo[0]) * k) + 20, 3), 18, np.uint8)
    for s in sel:
        r = ((np.c_[s["x_unsmoothed"], s["y_unsmoothed"]] - lo) * k).astype(int) + [10, 30]
        c = ((np.c_[s["x"], s["y"]] - lo) * k).astype(int) + [10, 30]
        for p, it in zip(r, s["interpolated"]):
            cv2.circle(img, tuple(p), 1, GREEN if it else (120, 120, 120), -1)
        cv2.polylines(img, [c], False, BLUE if s["track_id"] == 12 else AMBER, 1, cv2.LINE_AA)
        cv2.putText(img, s["segment_id"], tuple(c[-1]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1)
    cv2.putText(img, "grey dots = unsmoothed observed samples, green = interpolated, lines = cleaned (Savitzky-Golay 7/2)", (10, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1)
    cv2.imwrite(str(out / "raw_vs_clean.jpg"), img)


def registration_checks(cfg, reg, out, frames=(300, 640, 760)):
    ref = cv2.imread(str(cfg["_out"] / "reference_frame.png"))
    cap = cv2.VideoCapture(cfg["_video_path"])
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, fr = cap.read()
        rec = reg["frames"][f]; H = rec["H_reg"] or rec.get("H_candidate")
        raw_blend = cv2.addWeighted(ref, 0.5, fr, 0.5, 0)
        warped = cv2.warpPerspective(fr, np.array(H), (fr.shape[1], fr.shape[0]))
        reg_blend = cv2.addWeighted(ref, 0.5, warped, 0.5, 0)
        for name, (x, y) in cfg["registration"]["landmarks_px"]:
            for im in (raw_blend, reg_blend):
                cv2.circle(im, (int(x), int(y)), 10, RED, 1)
        crop = lambda im: im[480:880, 560:1400]
        top = np.hstack([crop(raw_blend), crop(reg_blend)])
        cv2.putText(top, f"frame {f} status={rec['status']} {rec['reason']}  left: unregistered blend   right: registered blend (H_reg{' candidate' if rec['H_reg'] is None else ''})",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)
        cv2.imwrite(str(out / f"registration_check_{f}.jpg"), top)


def main():
    cfg = load_config(sys.argv[1]); out = cfg["_out"] / "review"; out.mkdir(exist_ok=True)
    raw, reg, cal, segs, check = load(cfg)
    candidate_clips(cfg, raw, reg, cal, segs, check, out)
    # review sample: candidates, 586's neighbours during its occlusion gap, plus a fixed random sample
    T = index_raw(raw)
    def centre(b): return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    neigh = set()
    for f in range(260, 330, 5):
        if f in T[586]:
            c0 = centre(T[586][f][2])
            for tid, rec in T.items():
                if tid != 586 and f in rec and np.hypot(*(np.subtract(centre(rec[f][2]), c0))) < 70:
                    neigh.add(tid)
    moving = sorted({s["track_id"] for s in segs if s["quality"]["moving"]} - {12, 586, 66, 64} - neigh)
    rnd = list(np.random.default_rng(7).choice(moving, size=min(8, len(moving)), replace=False))
    ids = [12, 586, 66, 64] + sorted(neigh)[:4] + [int(x) for x in rnd]
    print("review ids:", ids, "neighbours of 586:", sorted(neigh))
    app = filmstrips(cfg, raw, ids, out)
    print(json.dumps(app, indent=1))
    birdseye(cfg, cal, segs, check, out)
    raw_vs_clean(segs, out)
    registration_checks(cfg, reg, out)
    write_json(out / "review_ids.json", {"ids": ids, "neighbours_of_586": sorted(neigh), "random_seed": 7})


if __name__ == "__main__":
    main()
