"""Load a scene configuration (JSON) and resolve paths relative to the project root."""
from __future__ import annotations

import json
import pathlib

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_config(path: str | pathlib.Path) -> dict:
    path = pathlib.Path(path)
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg["_config_path"] = str(path)
    cfg["_video_path"] = str(PROJECT_ROOT / cfg["video"])
    out = PROJECT_ROOT / cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    cfg["_out"] = out
    return cfg


def read_json(path: str | pathlib.Path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def write_json(path: str | pathlib.Path, obj, indent: int | None = None) -> None:
    pathlib.Path(path).write_text(json.dumps(obj, indent=indent), encoding="utf-8")
