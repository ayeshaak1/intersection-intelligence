"""Regression tests: calibration uncertainty in scene.json is scene-specific and config-driven.

Previously export.py hard-coded Villahermosa's contact-point offset (0.087 nu) and its
'paseo_tabasco_parallel' validation group for every scene."""
import json

from src.config import PROJECT_ROOT
from src.export import calibration_uncertainty

CAL = {"focal_px": 1830, "H_cal_sensitivity": {"1600": [], "2200": []},
       "validation": {"north_south_parallel": {"max_pairwise_dev_deg": 1.83},
                      "paseo_tabasco_parallel": {"max_pairwise_dev_deg": 0.5}}}


def _config(name):
    return json.loads((PROJECT_ROOT / "configs" / f"{name}.json").read_text(encoding="utf-8"))


def test_unestablished_uncertainty_is_unknown_not_borrowed():
    u = calibration_uncertainty({}, CAL)
    assert u["contact_point_offset_nu_p50"] is None
    assert "paseo_tabasco_parallel_lines" not in u
    assert 0.087 not in u.values()


def test_villahermosa_values_come_from_its_config():
    u = calibration_uncertainty(_config("villahermosa")["calibration"], CAL)
    assert u["contact_point_offset_nu_p50"] == 0.087
    assert u["paseo_tabasco_parallel_lines"] == {"max_pairwise_dev_deg": 0.5}


def test_other_scenes_do_not_inherit_villahermosa_values():
    for name in ("taiwan", "wroclaw"):
        path = PROJECT_ROOT / "configs" / f"{name}.json"
        if not path.exists():
            continue
        u = calibration_uncertainty(_config(name)["calibration"], CAL)
        assert u["contact_point_offset_nu_p50"] is None
        assert "paseo_tabasco_parallel_lines" not in u


def test_villahermosa_export_unchanged():
    """The exported Villahermosa uncertainty block is identical to the pre-fix scene.json."""
    scene = PROJECT_ROOT / "outputs" / "villahermosa" / "scene.json"
    cal = PROJECT_ROOT / "outputs" / "villahermosa" / "calibration.json"
    if not (scene.exists() and cal.exists()):
        return  # generated outputs are git-ignored; skip on a fresh clone
    old = json.loads(scene.read_text(encoding="utf-8"))["calibration"]["uncertainty"]
    new = calibration_uncertainty(_config("villahermosa")["calibration"], json.loads(cal.read_text(encoding="utf-8")))
    assert new == old
