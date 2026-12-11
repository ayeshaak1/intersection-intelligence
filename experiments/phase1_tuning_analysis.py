"""Phase 1: compare tracker variants on identity continuity of anchor vehicles (not ID totals).

For each anchor vehicle (defined by a Phase 0B box at an anchor frame), each variant's
matching track is found by IoU. The longest matching track across variants becomes the
reference box sequence. For every variant we then report, over the reference span:
  - coverage: fraction of reference frames with a box (IoU >= 0.5) from that variant
  - ids_used: how many distinct track IDs cover the vehicle (1 = no fragmentation)
  - drift_frames: frames where an ID that covered the vehicle sits on something else
    (IoU < 0.1 with the reference) while the reference vehicle is still present -> possible switch
Reference sequences can themselves contain errors; they are reviewed visually afterwards.

Usage: .venv/Scripts/python.exe experiments/phase1_tuning_analysis.py outputs/villahermosa
"""
import json
import pathlib
import sys
from collections import defaultdict

import numpy as np

out = pathlib.Path(sys.argv[1])
variants = sorted(p.name for p in (out / "tuning").iterdir() if (p / "raw_tracking.json").exists())
P0B = json.load(open("runs/phase0b/villahermosa_1280/tracks_raw.json"))  # {id: [(frame, x, ybottom, cls, conf)]}


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def by_track(raw):
    T = defaultdict(dict)
    for f, rows in enumerate(raw["tracks"]):
        for r in rows:
            T[r[0]][f] = r[3:7]
    return T


data = {v: json.load(open(out / "tuning" / v / "raw_tracking.json")) for v in variants}
tracks = {v: by_track(d) for v, d in data.items()}

# Anchor = Phase 0B track id at a frame in the middle of its life; locate its box via the A0 run
# (A0 reproduces Phase 0B's configuration), matching the stored bottom-centre point.
anchors = {}
for tid in ("12", "2108", "861", "64"):
    pts = P0B[tid]; f, x, yb = pts[len(pts) // 2][:3]
    best = min(((abs((b[0] + b[2]) / 2 - x) + abs(b[3] - yb), k, b) for k, fr in tracks["A0_conf025_buf30"].items()
                for ff, b in fr.items() if ff == f), default=None)
    anchors[tid] = (f, best[2])

report = {}
for name, (f0, box0) in anchors.items():
    # candidate track per variant at the anchor frame
    cand = {}
    for v in variants:
        m = max(((iou(b, box0), k) for k, fr in tracks[v].items() for ff, b in fr.items() if ff == f0), default=(0, None))
        cand[v] = m[1] if m[0] > 0.5 else None
    ref_v = max((v for v in variants if cand[v] is not None), key=lambda v: len(tracks[v][cand[v]]))
    ref = tracks[ref_v][cand[ref_v]]
    rep = {"anchor_frame": f0, "reference": f"{ref_v}:{cand[ref_v]}", "ref_span": [min(ref), max(ref)], "variants": {}}
    for v in variants:
        ids, covered, drift = set(), 0, 0
        for f, rb in ref.items():
            hit = [k for k, fr in tracks[v].items() if f in fr and iou(fr[f], rb) >= 0.5]
            if hit:
                covered += 1; ids.update(hit)
        for k in ids:  # frames where a covering ID is on something else while the reference vehicle exists
            for f, b in tracks[v][k].items():
                if f in ref and iou(b, ref[f]) < 0.1:
                    drift += 1
        rep["variants"][v] = {"anchor_id": cand[v], "anchor_track_span": [min(tracks[v][cand[v]]), max(tracks[v][cand[v]])] if cand[v] else None,
                              "coverage": round(covered / len(ref), 3), "ids_used": sorted(ids), "drift_frames": drift}
    report[name] = rep

summary = {}
for v in variants:
    L = np.array([len(fr) for fr in tracks[v].values()]); fps = data[v]["meta"]["fps"]
    summary[v] = {"unique_ids": int(len(L)), "ids_ge_2s": int((L >= 2 * fps).sum()), "ids_ge_5s": int((L >= 5 * fps).sum()),
                  "ids_lt_1s": int((L < fps).sum()), "median_len_frames": float(np.median(L)),
                  "det_ms_p50": data[v]["timing_ms"]["detect"]["p50"], "track_ms_p50": data[v]["timing_ms"]["track"]["p50"]}
result = {"summary": summary, "anchors": report}
(out / "tuning" / "tuning_report.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=1))
