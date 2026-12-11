"""What-if timing model: hand-computed expectations."""
import copy

import pytest

from src.simulation import original_time, simulate_event, simulate_time, simulated_position

EVENT = {"event_id": "E1", "t_a": 5.0, "t_b": 7.0, "gap_s": 2.0, "first": "a"}   # A enters at 0, B at 2


def test_formula():
    assert simulate_time(5, 0, 2, 1) == pytest.approx(3.5)       # 0 + 5/2 + 1
    assert simulate_time(7, 2, 1, 0) == pytest.approx(7)         # identity at defaults
    assert simulate_time(2, 2, 3, 0) == pytest.approx(2)         # entry moment is the fixed point


def test_inverse_roundtrip():
    for m, d in [(0.5, 0), (2, 1.5), (1.3, -0.7)]:
        assert original_time(simulate_time(6.2, 1.0, m, d), 1.0, m, d) == pytest.approx(6.2)


def test_delay_closes_gap():
    r = simulate_event(EVENT, 0, 2, a={"entry_delay": 2})
    assert (r["t_a"], r["t_b"], r["gap_s"]) == pytest.approx((7, 7, 0))


def test_faster_user_changes_order():
    r = simulate_event(EVENT, 0, 2, b={"speed_multiplier": 2})   # t_b = 2 + 5/2 = 4.5
    assert r["t_b"] == pytest.approx(4.5) and r["gap_s"] == pytest.approx(0.5)
    assert r["first"] == "b" and r["order_changed"]


def test_observed_event_is_immutable():
    before = copy.deepcopy(EVENT)
    r = simulate_event(EVENT, 0, 2, a={"speed_multiplier": 3, "entry_delay": 1})
    assert EVENT == before and r["observed"]["gap_s"] == 2.0


def test_invalid_multiplier():
    for m in (0, -1, float("nan")):
        with pytest.raises(ValueError):
            simulate_time(1, 0, m)


def test_simulated_position():
    s = {"t": [0, 10], "x": [0, 10], "y": [0, 0]}
    assert simulated_position(s, 3.5, 2, 1) == pytest.approx((5, 0))   # shows observed t = 5
    assert simulated_position(s, 0.5, 1, 1) is None                    # not yet entered
    assert simulated_position(s, 6.5, 2, 1) is None                    # already left (t_orig = 11)
