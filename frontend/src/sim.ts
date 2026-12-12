// What-if timing model. Exact port of src/simulation.py (Python is the reference implementation).
//   t_new      = t_start + (t_original - t_start) / k + d
//   t_original = t_start + (tau - t_start - d) * k          (inverse, for animation)
import type { CrossingEvent, Segment, SimParams } from "./types";

function check(k: number) {
  if (!(Number.isFinite(k) && k > 0)) throw new Error("speed_multiplier must be a positive finite number");
}

export function simulateTime(tOriginal: number, tStart: number, k = 1, d = 0): number {
  check(k);
  return tStart + (tOriginal - tStart) / k + d;
}

export function originalTime(tau: number, tStart: number, k = 1, d = 0): number {
  check(k);
  return tStart + (tau - tStart - d) * k;
}

export interface SimResult { t_a: number; t_b: number; gap_s: number; first: "a" | "b"; order_changed: boolean }

export function simulateEvent(ev: CrossingEvent, tStartA: number, tStartB: number, a: SimParams, b: SimParams): SimResult {
  const ta = simulateTime(ev.t_a, tStartA, a.speed_multiplier, a.entry_delay);
  const tb = simulateTime(ev.t_b, tStartB, b.speed_multiplier, b.entry_delay);
  const first = ta <= tb ? "a" : "b";
  return { t_a: ta, t_b: tb, gap_s: Math.abs(ta - tb), first, order_changed: first !== ev.first };
}

/** Largest index i with arr[i] <= v (arr ascending); -1 if v < arr[0]. */
export function floorIndex(arr: number[], v: number): number {
  let lo = 0, hi = arr.length - 1, ans = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid] <= v) { ans = mid; lo = mid + 1; } else hi = mid - 1;
  }
  return ans;
}

/** Observed road-plane position at time t, or null outside the segment span (no stale positions). */
export function positionAt(seg: Segment, t: number): [number, number] | null {
  const ts = seg.samples.t;
  if (t < ts[0] || t > ts[ts.length - 1]) return null;
  const i = floorIndex(ts, t);
  if (i >= ts.length - 1) return [seg.samples.x[i], seg.samples.y[i]];
  const u = (t - ts[i]) / (ts[i + 1] - ts[i]);
  return [seg.samples.x[i] + u * (seg.samples.x[i + 1] - seg.samples.x[i]),
          seg.samples.y[i] + u * (seg.samples.y[i + 1] - seg.samples.y[i])];
}

/** Simulated position at display time tau: the observed position at the mapped original time. */
export function simulatedPosition(seg: Segment, tau: number, p: SimParams): [number, number] | null {
  return positionAt(seg, originalTime(tau, seg.t_start, p.speed_multiplier, p.entry_delay));
}

export const isObserved = (p: SimParams) => p.speed_multiplier === 1 && p.entry_delay === 0;
