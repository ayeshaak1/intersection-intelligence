"""Phase 1 controlled tracker experiment: one variable changed at a time.

A0 = Phase 0B baseline (detector conf 0.25 -> ByteTrack low-score stage receives nothing)
A1 = detector conf 0.10 (low-score stage active), track_buffer 30
A2 = detector conf 0.10, track_buffer 60

Usage: .venv/Scripts/python.exe experiments/phase1_tracker_tuning.py configs/villahermosa.json
Writes outputs/<scene>/tuning/<variant>/raw_tracking.json
"""
import copy, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.config import load_config, write_json
from src.tracking import run_detection_tracking

VARIANTS = {"A0_conf025_buf30": (0.25, 30), "A1_conf010_buf30": (0.10, 30), "A2_conf010_buf60": (0.10, 60)}

cfg = load_config(sys.argv[1])
only = sys.argv[2:] or list(VARIANTS)
for name in only:
    conf, buf = VARIANTS[name]
    det = copy.deepcopy(cfg["detection"]); det["conf"] = conf
    trk = copy.deepcopy(cfg["tracking"]); trk["track_buffer"] = buf
    raw = run_detection_tracking(cfg["_video_path"], det, trk, strict=False)
    out = cfg["_out"] / "tuning" / name; out.mkdir(parents=True, exist_ok=True)
    write_json(out / "raw_tracking.json", raw)
    print(name, "frames", raw["meta"]["frames_decoded"], "timing", raw["timing_ms"]["detect"], raw["timing_ms"]["track"], flush=True)
