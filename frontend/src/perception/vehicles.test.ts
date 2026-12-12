import { describe, expect, it } from "vitest";
import type { Overlay, Scene, Segment } from "../types";
import { boxAxisAngle, buildTracks, movementHeadings, orientationAt } from "./vehicles";
import { makeView } from "./view";

const I = [1, 0, 0, 0, 1, 0, 0, 0, 1];

function seg(id: number, sid: string, x: number[], y: number[], moving: boolean, frame0 = 0): Segment {
  const frame = x.map((_, i) => frame0 + i);
  return { track_id: id, segment_id: sid, category: "vehicle", class_majority: "car", t_start: frame0 / 30, t_end: (frame0 + x.length - 1) / 30,
    samples: { frame, t: frame.map((f) => f / 30), x, y, interpolated: x.map(() => false), conf: x.map(() => 0.8) },
    quality: { moving }, review: { status: "unreviewed", notes: "" } };
}

function scene(tracks: Segment[], nFrames = 40): Scene {
  return { tracks, events: [], calibration: { H_cal: I }, registration: { frames: Array.from({ length: nFrames }, (_, f) => ({ frame: f, status: "ok", reason: "", H_reg: I })) },
  } as unknown as Scene;
}

describe("movementHeadings", () => {
  it("follows the direction of travel and holds the last reliable heading when stopped", () => {
    const x = [0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1];
    const h = movementHeadings(x, x.map(() => 0), null, 2, 0.012);
    expect(h[2]).toBeCloseTo(0);
    expect(h[h.length - 1]).toBeCloseTo(0); // stopped: held, not reset or spun by jitter
  });
  it("returns null (no invented heading) for a vehicle that never moved", () => {
    expect(movementHeadings([0, 0.001, 0, 0.001], [0, 0, 0, 0])).toEqual([null, null, null, null]);
  });
});

describe("orientation", () => {
  it("uses the box axis (front unknown) for a stationary vehicle with no movement history", () => {
    const s = seg(7, "7.0", [1, 1, 1], [2, 2, 2], false);
    const overlay: Overlay = { frames: [[7, 0, 0, 40, 10], [7, 0, 0, 40, 10], [7, 0, 0, 40, 10]] };
    const [t] = buildTracks(scene([s], 3), overlay);
    expect(orientationAt(t, 1)).toEqual({ angle: 0, source: "box" });
    expect(t.movingTrack).toBe(false);
  });
  it("carries a track's last movement heading into its later stationary segment", () => {
    const moving = seg(3, "3.0", Array.from({ length: 20 }, (_, i) => i * 0.02), Array(20).fill(0), true);
    const parked = seg(3, "3.1", [0.5, 0.5, 0.5], [0, 0, 0], false, 25);
    const tracks = buildTracks(scene([parked, moving]), { frames: [] });
    const p = tracks.find((t) => t.seg.segment_id === "3.1")!;
    expect(orientationAt(p, 0)?.source).toBe("movement");
    expect(p.movingTrack).toBe(true);
  });
  it("box axis follows the longer image side", () => {
    expect(boxAxisAngle([0, 0, 10, 40], I)).toBeCloseTo(Math.PI / 2);
  });
});

describe("tilted view", () => {
  it("keeps the plane inside the canvas and draws far rows smaller than near rows", () => {
    const v = makeView([0, 0, 1, 1], 1000, 600, 32);
    for (const [x, y] of [[0, 0], [1, 0], [0, 1], [1, 1]]) {
      const [sx, sy] = v.project(x, y);
      expect(sx).toBeGreaterThanOrEqual(-1e-6); expect(sx).toBeLessThanOrEqual(1000 + 1e-6);
      expect(sy).toBeGreaterThanOrEqual(-1e-6); expect(sy).toBeLessThanOrEqual(600 + 1e-6);
    }
    expect(v.scaleAt(0.5, 0)).toBeLessThan(v.scaleAt(0.5, 1));
  });
});
