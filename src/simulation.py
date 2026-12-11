"""Counterfactual ("what-if") timing simulation.  [Ours]

Question answered: "If road user A had moved k times faster along exactly the same path,
or entered d seconds later, when would it have reached the crossing point, and what would
the arrival-time gap have been?"

Model, per road user (segment) with entry time t_start = first sample of its segment:
    t_new = t_start + (t_original - t_start) / speed_multiplier + entry_delay
The whole observed motion is time-scaled about the entry moment, so the speed *profile*
(stops, accelerations) is preserved and only stretched or compressed. The inverse, used
to animate a simulated user at display time tau:
    t_original = t_start + (tau - t_start - entry_delay) * speed_multiplier

Assumptions (stated in the UI and the data contract):
  * paths are fixed: the simulated user follows its observed path exactly;
  * nobody reacts: other users keep their observed timing; there is no interaction;
  * speed_multiplier is relative (dimensionless); no physical speeds are involved.
Outputs are simulated arrival-time gaps only. No collision prediction, no risk score.

Observed data are never modified: every function returns new values.
"""
from __future__ import annotations

import numpy as np

MULTIPLIER_RANGE = (0.25, 4.0)


def _check(m: float):
    if not (np.isfinite(m) and m > 0):
        raise ValueError("speed_multiplier must be a positive finite number")


def simulate_time(t_original: float, t_start: float, speed_multiplier: float = 1.0, entry_delay: float = 0.0) -> float:
    _check(speed_multiplier)
    return t_start + (t_original - t_start) / speed_multiplier + entry_delay


def original_time(tau: float, t_start: float, speed_multiplier: float = 1.0, entry_delay: float = 0.0) -> float:
    """Inverse of simulate_time: which observed instant is shown at display time tau."""
    _check(speed_multiplier)
    return t_start + (tau - t_start - entry_delay) * speed_multiplier


def simulate_event(event: dict, t_start_a: float, t_start_b: float,
                   a: dict | None = None, b: dict | None = None) -> dict:
    """a, b: {"speed_multiplier": k, "entry_delay": d} for each user (defaults = observed)."""
    a = {"speed_multiplier": 1.0, "entry_delay": 0.0, **(a or {})}
    b = {"speed_multiplier": 1.0, "entry_delay": 0.0, **(b or {})}
    ta = simulate_time(event["t_a"], t_start_a, **a)
    tb = simulate_time(event["t_b"], t_start_b, **b)
    first = "a" if ta <= tb else "b"
    return {"event_id": event.get("event_id"), "t_a": ta, "t_b": tb, "gap_s": abs(ta - tb), "first": first,
            "order_changed": first != event["first"], "inputs": {"a": a, "b": b},
            "observed": {"t_a": event["t_a"], "t_b": event["t_b"], "gap_s": event["gap_s"]}}


def simulated_position(segment: dict, tau: float, speed_multiplier: float = 1.0, entry_delay: float = 0.0):
    """Road-plane position of a simulated user at display time tau, or None if the user is
    not present then (before its simulated entry or after its simulated exit)."""
    t = np.asarray(segment["t"], float)
    to = original_time(tau, t[0], speed_multiplier, entry_delay)
    if to < t[0] or to > t[-1]:
        return None
    return float(np.interp(to, t, segment["x"])), float(np.interp(to, t, segment["y"]))
