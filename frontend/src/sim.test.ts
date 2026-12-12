// Parity checks: same hand-computed expectations as tests/test_simulation.py.
import { describe, expect, it } from "vitest";
import { originalTime, positionAt, simulateEvent, simulateTime, simulatedPosition } from "./sim";
import type { CrossingEvent, Segment } from "./types";

const EV = { event_id: "E1", t_a: 5, t_b: 7, gap_s: 2, first: "a" } as CrossingEvent; // A enters at 0, B at 2
const seg = (t: number[], x: number[], y: number[]) =>
  ({ t_start: t[0], t_end: t[t.length - 1], samples: { t, x, y } }) as unknown as Segment;

describe("simulation parity with src/simulation.py", () => {
  it("formula", () => {
    expect(simulateTime(5, 0, 2, 1)).toBeCloseTo(3.5);
    expect(simulateTime(7, 2, 1, 0)).toBeCloseTo(7);
    expect(simulateTime(2, 2, 3, 0)).toBeCloseTo(2);
  });
  it("inverse round-trip", () => {
    for (const [k, d] of [[0.5, 0], [2, 1.5], [1.3, -0.7]]) expect(originalTime(simulateTime(6.2, 1, k, d), 1, k, d)).toBeCloseTo(6.2);
  });
  it("delay closes the gap", () => {
    const r = simulateEvent(EV, 0, 2, { speed_multiplier: 1, entry_delay: 2 }, { speed_multiplier: 1, entry_delay: 0 });
    expect([r.t_a, r.t_b, r.gap_s]).toEqual([7, 7, 0]);
  });
  it("faster user changes order", () => {
    const r = simulateEvent(EV, 0, 2, { speed_multiplier: 1, entry_delay: 0 }, { speed_multiplier: 2, entry_delay: 0 });
    expect(r.t_b).toBeCloseTo(4.5); expect(r.gap_s).toBeCloseTo(0.5);
    expect(r.first).toBe("b"); expect(r.order_changed).toBe(true);
  });
  it("rejects invalid multipliers", () => {
    for (const k of [0, -1, NaN]) expect(() => simulateTime(1, 0, k)).toThrow();
  });
  it("positions: no stale samples, simulated mapping", () => {
    const s = seg([0, 10], [0, 10], [0, 0]);
    expect(positionAt(s, -0.1)).toBeNull();
    expect(positionAt(s, 10.1)).toBeNull();
    expect(simulatedPosition(s, 3.5, { speed_multiplier: 2, entry_delay: 1 })).toEqual([5, 0]);
    expect(simulatedPosition(s, 0.5, { speed_multiplier: 1, entry_delay: 1 })).toBeNull();
    expect(simulatedPosition(s, 6.5, { speed_multiplier: 2, entry_delay: 1 })).toBeNull();
  });
  it("Villahermosa E002 at defaults reproduces the observed gap", () => {
    const e = { t_a: 11.1204, t_b: 13.6071, gap_s: 2.4867, first: "a" } as CrossingEvent;
    const r = simulateEvent(e, 0, 11.6, { speed_multiplier: 1, entry_delay: 0 }, { speed_multiplier: 1, entry_delay: 0 });
    expect(r.gap_s).toBeCloseTo(2.4867, 4); expect(r.order_changed).toBe(false);
  });
});
