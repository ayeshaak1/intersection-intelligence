"""Configuration guard for detector vs ByteTrack thresholds (no model or video needed)."""
import pytest

from src.tracking import check_threshold_config

TRK = {"track_high_thresh": 0.25, "track_low_thresh": 0.10}


@pytest.mark.parametrize("conf", [0.05, 0.10])           # 0.10 == low thresh is the allowed boundary
def test_allowed(conf):
    check_threshold_config(conf, TRK)


@pytest.mark.parametrize("conf", [0.1000001, 0.25, 0.5])  # Phase 0/0B used 0.25 -> must be rejected
def test_rejected(conf):
    with pytest.raises(ValueError):
        check_threshold_config(conf, TRK)


def test_inverted_tracker_thresholds_rejected():
    with pytest.raises(ValueError):
        check_threshold_config(0.1, {"track_high_thresh": 0.1, "track_low_thresh": 0.2})
