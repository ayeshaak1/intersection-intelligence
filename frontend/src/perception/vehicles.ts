// Per-vehicle state for the perception scene. Everything here is derived from scene.json samples
// (road-plane positions computed by the pipeline) and the tracker's boxes; nothing is invented.
import { apply, mul } from "../geom";
import type { Overlay, Scene, Segment } from "../types";

/** Schematic footprint [length, width] in normalized road-plane units. Illustrative, NOT measured. */
export const SCHEMATIC_SIZE: Record<string, [number, number]> = {
  car: [0.13, 0.058], bus: [0.3, 0.075], truck: [0.22, 0.07],
  motorcycle: [0.06, 0.024], bicycle: [0.06, 0.02], person: [0.025, 0.025],
};
export const sizeOf = (cls: string): [number, number] => SCHEMATIC_SIZE[cls] ?? SCHEMATIC_SIZE.car;

export interface Orientation {
  angle: number;
  /** "movement": heading of travel (front known). "box": axis of the detection box only (front unknown). */
  source: "movement" | "box";
}

export interface VehicleTrack {
  seg: Segment;
  byFrame: Map<number, number>;
  /** Movement-derived heading per sample, carried forward from the last reliable value; null before any. */
  heading: (number | null)[];
  /** Fallback axis (radians) from the tracker's box aspect, projected to the plane; null if unavailable. */
  boxAxis: number | null;
  /** True if any segment of this track moved (pipeline 'moving' flag). */
  movingTrack: boolean;
}

/**
 * Heading of travel from the change in position over a centred window of samples.
 * Only updated when the displacement exceeds `minDisp` (nu), so jitter of a nearly stopped vehicle
 * does not spin it; otherwise the previous reliable heading is held. Starts from `initial`.
 */
export function movementHeadings(x: number[], y: number[], initial: number | null = null, half = 6, minDisp = 0.012): (number | null)[] {
  const out: (number | null)[] = [];
  let last = initial;
  for (let k = 0; k < x.length; k++) {
    const a = Math.max(0, k - half), b = Math.min(x.length - 1, k + half);
    const dx = x[b] - x[a], dy = y[b] - y[a];
    if (Math.hypot(dx, dy) > minDisp) last = Math.atan2(dy, dx);
    out.push(last);
  }
  return out;
}

/** Long axis of an image box (x1,y1,x2,y2) mapped to the road plane by M (image px -> plane). Front/back is undetermined. */
export function boxAxisAngle(box: number[], M: number[]): number | null {
  const [x1, y1, x2, y2] = box;
  const cx = (x1 + x2) / 2, cy = (y1 + y2) / 2, w = x2 - x1, h = y2 - y1;
  const [p, q] = w >= h ? [[x1, cy], [x2, cy]] : [[cx, y1], [cx, y2]];
  const a = apply(M, p[0], p[1]), b = apply(M, q[0], q[1]);
  if (!a || !b) return null;
  return Math.atan2(b[1] - a[1], b[0] - a[0]);
}

function boxOf(overlay: Overlay, frame: number, id: number): number[] | null {
  const rows = overlay.frames[frame] ?? [];
  for (let k = 0; k < rows.length; k += 5) if (rows[k] === id) return rows.slice(k + 1, k + 5);
  return null;
}

export function buildTracks(scene: Scene, overlay: Overlay): VehicleTrack[] {
  const segs = [...scene.tracks].sort((a, b) => a.track_id - b.track_id || a.t_start - b.t_start);
  const movingIds = new Set(segs.filter((s) => s.quality.moving).map((s) => s.track_id));
  const carry = new Map<number, number | null>(); // last reliable heading per track, across its segments
  return segs.map((seg) => {
    const { x, y, frame } = seg.samples;
    const heading = seg.quality.moving ? movementHeadings(x, y, carry.get(seg.track_id) ?? null) : x.map(() => carry.get(seg.track_id) ?? null);
    carry.set(seg.track_id, heading[heading.length - 1] ?? null);
    const mid = frame[Math.floor(frame.length / 2)];
    const box = boxOf(overlay, mid, seg.track_id);
    const Hreg = scene.registration.frames[mid]?.H_reg;
    const boxAxis = box && Hreg ? boxAxisAngle(box, mul(scene.calibration.H_cal, Hreg)) : null;
    return { seg, byFrame: new Map(frame.map((f, i) => [f, i])), heading, boxAxis, movingTrack: movingIds.has(seg.track_id) };
  });
}

export function orientationAt(t: VehicleTrack, i: number): Orientation | null {
  const h = t.heading[i];
  if (h !== null && h !== undefined) return { angle: h, source: "movement" };
  if (t.boxAxis !== null) return { angle: t.boxAxis, source: "box" };
  return null;
}
