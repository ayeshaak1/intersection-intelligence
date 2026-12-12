// Canvas renderer for the perception scene: stylized static map + computed vehicle positions.
import { apply } from "../geom";
import type { View } from "./view";
import { orientationAt, sizeOf, type VehicleTrack } from "./vehicles";

export interface MapFeature { kind: "block" | "island" | "line" | "dashed" | "yellow" | "box" | "zebra"; pts: number[][] }
export interface TracedMap { note: string; features: MapFeature[] }
type P = [number, number];

export const PAL = {
  void: "#05080D", asphalt: "#1E2A3A", block: "#070A0F", curb: "#3A4D68",
  island: "#112828", islandEdge: "#3B7166", paint: "rgba(226,236,248,0.78)", paintSoft: "rgba(226,236,248,0.45)",
  yellow: "rgba(250,204,21,0.75)",
  moving: { body: "#1E86DB", roof: "#6CC8FF", glass: "#081424", edge: "#B5E6FF", trail: "76,201,255" },
  parked: { body: "#344156", roof: "#506079", glass: "#121A25", edge: "#7A8BA5", trail: "148,163,184" },
};

/** Map features from reference-frame pixels to road-plane coordinates (nu). */
export function mapToPlane(map: TracedMap, Hcal: number[]): { kind: MapFeature["kind"]; pts: P[] }[] {
  return map.features.map((f) => ({ kind: f.kind, pts: f.pts.map(([x, y]) => apply(Hcal, x, y)).filter((p): p is P => p !== null) }));
}

const lerp = (a: P, b: P, t: number): P => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
const dist = (a: P, b: P) => Math.hypot(b[0] - a[0], b[1] - a[1]);

function path(ctx: CanvasRenderingContext2D, pts: P[], close: boolean) {
  ctx.beginPath();
  pts.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
  if (close) ctx.closePath();
}

/** Draw the static map into ctx (call once per resize and cache as a bitmap). */
export function drawMap(ctx: CanvasRenderingContext2D, W: number, H: number, plane: ReturnType<typeof mapToPlane>, view: View, dpr: number) {
  ctx.fillStyle = PAL.asphalt; ctx.fillRect(0, 0, W, H);
  const pr = (pts: P[]) => pts.map((p) => view.project(p[0], p[1]));
  ctx.lineJoin = "round"; ctx.lineCap = "round";
  for (const f of plane) {
    if (f.kind !== "block" && f.kind !== "island") continue;
    path(ctx, pr(f.pts), true);
    ctx.fillStyle = f.kind === "block" ? PAL.block : PAL.island; ctx.fill();
    ctx.strokeStyle = f.kind === "block" ? PAL.curb : PAL.islandEdge; ctx.lineWidth = 2 * dpr; ctx.stroke();
  }
  for (const f of plane) {
    if (f.kind === "zebra" && f.pts.length === 4) {
      // long axis of the band decides stripe direction; stripes span the short side
      let [a0, a1, b1, b0] = f.pts; // edges a0->a1 and b0->b1
      if (dist(f.pts[0], f.pts[1]) + dist(f.pts[3], f.pts[2]) < dist(f.pts[1], f.pts[2]) + dist(f.pts[0], f.pts[3])) {
        [a0, a1, b1, b0] = [f.pts[1], f.pts[2], f.pts[3], f.pts[0]];
      }
      const len = (dist(a0, a1) + dist(b0, b1)) / 2, n = Math.max(3, Math.round(len / 0.03));
      ctx.fillStyle = PAL.paintSoft;
      for (let i = 0; i < n; i++) {
        const s = (i + 0.2) / n, e = (i + 0.7) / n;
        path(ctx, pr([lerp(a0, a1, s), lerp(a0, a1, e), lerp(b0, b1, e), lerp(b0, b1, s)]), true); ctx.fill();
      }
      continue;
    }
    if (f.kind === "box") {
      path(ctx, pr(f.pts), true); ctx.strokeStyle = PAL.paintSoft; ctx.lineWidth = 1.5 * dpr; ctx.setLineDash([]); ctx.stroke(); continue;
    }
    if (f.kind === "line" || f.kind === "dashed" || f.kind === "yellow") {
      path(ctx, pr(f.pts), false);
      ctx.strokeStyle = f.kind === "yellow" ? PAL.yellow : PAL.paint;
      ctx.lineWidth = (f.kind === "yellow" ? 2.2 : 1.6) * dpr;
      ctx.setLineDash(f.kind === "dashed" ? [10 * dpr, 12 * dpr] : []);
      ctx.stroke(); ctx.setLineDash([]);
    }
  }
  // cinematic vignette
  const g = ctx.createRadialGradient(W / 2, H * 0.55, Math.min(W, H) * 0.25, W / 2, H * 0.55, Math.max(W, H) * 0.75);
  g.addColorStop(0, "rgba(5,8,13,0)"); g.addColorStop(1, "rgba(5,8,13,0.55)");
  ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);
}

type Style = typeof PAL.moving;

function drawVehicle(ctx: CanvasRenderingContext2D, view: View, x: number, y: number, ang: number, cls: string,
                     st: Style, frontKnown: boolean, dpr: number): P {
  const [L, Wd] = sizeOf(cls);
  const c = Math.cos(ang), s = Math.sin(ang);
  const at = (al: number, ac: number): P => view.project(x + c * al * L - s * ac * Wd, y + s * al * L + c * ac * Wd);
  const lift = view.scaleAt(x, y) * Wd * 0.32;
  const up = (p: P): P => [p[0], p[1] - lift];
  const quad = (pts: P[], fill: string) => { path(ctx, pts, true); ctx.fillStyle = fill; ctx.fill(); };
  const centre = view.project(x, y);
  if (cls === "person") {
    const r = Math.max(3 * dpr, view.scaleAt(x, y) * 0.012);
    ctx.beginPath(); ctx.arc(centre[0], centre[1], r, 0, Math.PI * 2); ctx.fillStyle = st.roof; ctx.fill();
    return centre;
  }
  const body = [at(0.5, 0.5), at(0.5, -0.5), at(-0.5, -0.5), at(-0.5, 0.5)];
  // contact shadow
  path(ctx, body.map((p) => [p[0] + 2 * dpr, p[1] + 3 * dpr] as P), true); ctx.fillStyle = "rgba(0,0,0,0.45)"; ctx.fill();
  quad(body, st.body);
  ctx.strokeStyle = st.edge; ctx.lineWidth = 1.2 * dpr; ctx.setLineDash(frontKnown ? [] : [3 * dpr, 3 * dpr]); path(ctx, body, true); ctx.stroke(); ctx.setLineDash([]);
  if (cls === "motorcycle" || cls === "bicycle") return centre;
  const long = cls === "bus" || cls === "truck";
  // roof span along the body (fractions of length); symmetric when the front is unknown
  const [rb, rf] = long ? [-0.46, 0.4] : frontKnown ? [-0.3, 0.14] : [-0.22, 0.22];
  const roof = [at(rf, 0.38), at(rf, -0.38), at(rb, -0.38), at(rb, 0.38)].map(up);
  if (frontKnown) {
    // windshield (front) and rear window: glass between body edge and the lifted roof edge
    const fw = long ? 0.47 : 0.33, rw = long ? -0.48 : -0.4;
    quad([at(fw, 0.42), at(fw, -0.42), roof[1], roof[0]], st.glass);
    if (!long) quad([roof[3], roof[2], at(rw, -0.4), at(rw, 0.4)], st.glass);
  }
  quad(roof, st.roof);
  return up(centre);
}

export interface FrameCtx { frame: number; fps: number }

export function drawVehicles(ctx: CanvasRenderingContext2D, view: View, tracks: VehicleTrack[], { frame, fps }: FrameCtx, dpr: number) {
  const trailN = Math.round(2.5 * fps);
  const visible: { t: VehicleTrack; i: number }[] = [];
  for (const t of tracks) { const i = t.byFrame.get(frame); if (i !== undefined) visible.push({ t, i }); }
  // trails first (moving tracks only), crisp lines with a fading tail
  for (const { t, i } of visible) {
    if (!t.movingTrack) continue;
    const { x, y } = t.seg.samples; const a = Math.max(0, i - trailN);
    ctx.lineCap = "round"; ctx.lineWidth = 3.2 * dpr;
    let prev = view.project(x[a], y[a]);
    for (let j = a + 1; j <= i; j++) {
      const p = view.project(x[j], y[j]); const al = (j - a) / Math.max(1, i - a);
      ctx.strokeStyle = `rgba(${PAL.moving.trail},${(0.95 * al * Math.sqrt(al)).toFixed(3)})`;
      ctx.beginPath(); ctx.moveTo(prev[0], prev[1]); ctx.lineTo(p[0], p[1]); ctx.stroke(); prev = p;
    }
  }
  // parked first, then moving on top; nearer (lower on screen) drawn later
  visible.sort((A, B) => Number(A.t.movingTrack) - Number(B.t.movingTrack) || A.t.seg.samples.y[A.i] - B.t.seg.samples.y[B.i]);
  const labels: { id: number; p: P }[] = [];
  for (const { t, i } of visible) {
    const { x, y } = t.seg.samples; const o = orientationAt(t, i);
    const st = t.movingTrack ? PAL.moving : PAL.parked;
    const cls = t.seg.class_majority;
    if (!o) {
      const c = view.project(x[i], y[i]); ctx.beginPath(); ctx.arc(c[0], c[1], 5 * dpr, 0, Math.PI * 2); ctx.fillStyle = st.roof; ctx.fill(); continue;
    }
    const top = drawVehicle(ctx, view, x[i], y[i], o.angle, cls, st, o.source === "movement", dpr);
    if (t.movingTrack) labels.push({ id: t.seg.track_id, p: top });
  }
  ctx.font = `600 ${Math.round(10.5 * dpr)}px ui-monospace, Consolas, monospace`; ctx.textBaseline = "middle";
  for (const { id, p } of labels) {
    const txt = `#${id}`, w = ctx.measureText(txt).width + 10 * dpr, h = 16 * dpr, lx = p[0] - w / 2, ly = p[1] - 30 * dpr;
    ctx.strokeStyle = "rgba(139,216,255,0.45)"; ctx.lineWidth = 1 * dpr;
    ctx.beginPath(); ctx.moveTo(p[0], p[1] - 6 * dpr); ctx.lineTo(p[0], ly + h); ctx.stroke();
    ctx.fillStyle = "rgba(6,14,24,0.85)"; ctx.beginPath(); ctx.roundRect(lx, ly, w, h, 4 * dpr); ctx.fill(); ctx.stroke();
    ctx.fillStyle = "#BFE8FF"; ctx.fillText(txt, lx + 5 * dpr, ly + h / 2 + 0.5 * dpr);
  }
}
