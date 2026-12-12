// Perception view: a photograph-free rendering of the tracked road-plane data.
// Every position, path and corridor below is drawn from scene.json samples; nothing is invented.
//   static layer  (redrawn on resize / event / view): grid, observed corridors, exclusions, dotted full paths, crossing point
//   dynamic layer (every video frame): other vehicles + fading trails, selected vehicles, alternative ghosts
import { useEffect, useMemo, useRef, useState } from "react";
import { C } from "../colors";
import { isObserved, positionAt, simulatedPosition, simulateTime } from "../sim";
import type { BirdseyeMeta, CrossingEvent, Scene, Segment, SimParams } from "../types";

interface Props {
  scene: Scene; meta: BirdseyeMeta; t: number; frameFailed: boolean;
  event: CrossingEvent; segA: Segment; segB: Segment; params: { a: SimParams; b: SimParams };
  view: "focus" | "full";
}

type Rect = [number, number, number, number];
type P2 = [number, number];
type Fit = (x: number, y: number) => P2;

const TRAIL_S = 1.0;        // fading trail length, seconds of recorded motion
const HEADING_DT = 0.25;    // heading = direction of travel over the last 0.25 s
const STILL_NU = 0.006;     // below this displacement in HEADING_DT the vehicle is drawn as stationary

/** Direction of travel at t from two recorded positions, or null if (nearly) stationary or out of span. */
function heading(pos: (t: number) => P2 | null, t: number): number | null {
  const p = pos(t); if (!p) return null;
  let q = pos(t - HEADING_DT), dir = 1;
  if (!q) { q = pos(t + HEADING_DT); dir = -1; }
  if (!q) return null;
  const dx = (p[0] - q[0]) * dir, dy = (p[1] - q[1]) * dir;
  return Math.hypot(dx, dy) < STILL_NU ? null : Math.atan2(dy, dx);
}

function arrow(ctx: CanvasRenderingContext2D, x: number, y: number, ang: number, size: number) {
  ctx.save(); ctx.translate(x, y); ctx.rotate(ang); ctx.beginPath();
  ctx.moveTo(size, 0); ctx.lineTo(-size * 0.75, size * 0.62); ctx.lineTo(-size * 0.4, 0); ctx.lineTo(-size * 0.75, -size * 0.62);
  ctx.closePath(); ctx.restore();
}

function polyline(ctx: CanvasRenderingContext2D, f: Fit, seg: Segment, from = -Infinity, until = Infinity) {
  const { t: ts, x, y } = seg.samples; let started = false; ctx.beginPath();
  for (let i = 0; i < ts.length; i++) {
    if (ts[i] < from) continue; if (ts[i] > until) break;
    const [px, py] = f(x[i], y[i]); if (started) ctx.lineTo(px, py); else { ctx.moveTo(px, py); started = true; }
  }
  if (until !== Infinity) { const p = positionAt(seg, until); if (p && started) ctx.lineTo(...f(...p)); }
  ctx.stroke();
}

/** Fading trail from sampled positions (pos(t) may be observed or retimed). */
function trail(ctx: CanvasRenderingContext2D, f: Fit, pos: (t: number) => P2 | null, t: number, rgb: string, width: number, maxA: number) {
  const n = 8; let prev = pos(t);
  for (let j = 1; j <= n && prev; j++) {
    const q = pos(t - (TRAIL_S * j) / n); if (!q) break;
    ctx.strokeStyle = `rgba(${rgb},${(maxA * (1 - (j - 1) / n)).toFixed(3)})`; ctx.lineWidth = width;
    ctx.beginPath(); ctx.moveTo(...f(...prev)); ctx.lineTo(...f(...q)); ctx.stroke(); prev = q;
  }
}

const RGB_A = "56,189,248", RGB_B = "251,191,36", RGB_GREY = "176,190,210";

export default function BirdsEye({ scene, meta, t, frameFailed, event, segA, segB, params, view }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const staticLayer = useRef<HTMLCanvasElement | null>(null);
  // Track the canvas's laid-out size: redraw on resize, and never draw into a 0-sized canvas
  // (drawImage throws on a 0×0 source, which would unmount the whole app).
  const [size, setSize] = useState({ w: 0, h: 0 });
  useEffect(() => {
    const cv = canvas.current; if (!cv) return;
    const ro = new ResizeObserver(([e]) => setSize({ w: Math.round(e.contentRect.width), h: Math.round(e.contentRect.height) }));
    ro.observe(cv); return () => ro.disconnect();
  }, []);

  const rect: Rect = useMemo(() => {
    if (view === "full") {
      // frame the area where vehicles were actually tracked (2nd–98th percentile of all samples), not the whole calibrated plane
      const xs = scene.tracks.flatMap((g) => g.samples.x).sort((a, b) => a - b), ys = scene.tracks.flatMap((g) => g.samples.y).sort((a, b) => a - b);
      const q = (a: number[], p: number) => a[Math.floor(p * (a.length - 1))], pad = 0.35;
      return [q(xs, 0.02) - pad, q(ys, 0.02) - pad, q(xs, 0.98) + pad, q(ys, 0.98) + pad];
    }
    const xs = [...segA.samples.x, ...segB.samples.x], ys = [...segA.samples.y, ...segB.samples.y];
    const pad = 0.3;
    return [Math.min(...xs) - pad, Math.min(...ys) - pad, Math.max(...xs) + pad, Math.max(...ys) + pad];
  }, [view, scene, segA, segB]);

  // plane (nu) -> canvas pixels: one uniform scale, aspect preserved, centred (never stretched)
  const fit = (W: number, H: number) => {
    const s = Math.min(W / (rect[2] - rect[0]), H / (rect[3] - rect[1]));
    const ox = (W - s * (rect[2] - rect[0])) / 2 - rect[0] * s, oy = (H - s * (rect[3] - rect[1])) / 2 - rect[1] * s;
    return { s, f: ((x: number, y: number) => [ox + x * s, oy + y * s]) as Fit, inv: (px: number, py: number): P2 => [(px - ox) / s, (py - oy) / s] };
  };

  // ---------- static layer ----------
  useEffect(() => {
    const cv = canvas.current; if (!cv) return;
    const r = cv.getBoundingClientRect(); const dpr = window.devicePixelRatio || 1;
    const W = Math.round(r.width * dpr), H = Math.round(r.height * dpr);
    if (W === 0 || H === 0) { staticLayer.current = null; return; }
    cv.width = W; cv.height = H;
    const off = document.createElement("canvas"); off.width = W; off.height = H;
    const ctx = off.getContext("2d")!; const { s, f, inv } = fit(W, H);

    // background with a faint central glow
    ctx.fillStyle = "#070B12"; ctx.fillRect(0, 0, W, H);
    const g = ctx.createRadialGradient(W / 2, H / 2, 0, W / 2, H / 2, Math.max(W, H) * 0.7);
    g.addColorStop(0, "rgba(56,189,248,0.045)"); g.addColorStop(1, "rgba(56,189,248,0)"); ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);

    // coordinate grid: 0.25 nu minor, 1 nu major (normalized units, not metres)
    const [x0, y0] = inv(0, 0), [x1, y1] = inv(W, H);
    for (const [step, a] of [[0.25, 0.035], [1, 0.08]] as const) {
      ctx.strokeStyle = `rgba(148,163,184,${a})`; ctx.lineWidth = dpr; ctx.beginPath();
      for (let gx = Math.ceil(x0 / step) * step; gx <= x1; gx += step) { const [px] = f(gx, 0); ctx.moveTo(Math.round(px) + 0.5, 0); ctx.lineTo(Math.round(px) + 0.5, H); }
      for (let gy = Math.ceil(y0 / step) * step; gy <= y1; gy += step) { const [, py] = f(0, gy); ctx.moveTo(0, Math.round(py) + 0.5); ctx.lineTo(W, Math.round(py) + 0.5); }
      ctx.stroke();
    }

    // observed traffic corridors: every tracked position in the clip, accumulated and blurred.
    // Where vehicles were seen is bright; nothing is drawn where no vehicle was tracked.
    const cor = document.createElement("canvas"); cor.width = W; cor.height = H;
    const cc = cor.getContext("2d")!; cc.globalCompositeOperation = "lighter"; cc.lineCap = "round"; cc.lineJoin = "round";
    cc.strokeStyle = "rgba(120,150,190,0.07)"; cc.fillStyle = "rgba(120,150,190,0.05)"; cc.lineWidth = Math.min(Math.max(3 * dpr, 0.08 * s), 14 * dpr);
    for (const seg of scene.tracks) {
      if (seg.quality.moving) polyline(cc, f, seg);
      else { const n = seg.samples.x.length, [px, py] = f(seg.samples.x[n >> 1], seg.samples.y[n >> 1]); cc.beginPath(); cc.arc(px, py, cc.lineWidth / 2, 0, 7); cc.fill(); }
    }
    ctx.filter = `blur(${Math.min(Math.max(2 * dpr, 0.03 * s), 5 * dpr)}px)`; ctx.drawImage(cor, 0, 0); ctx.filter = "none";

    // excluded below-grade roadways (not analysed)
    ctx.lineWidth = 1.2 * dpr; ctx.setLineDash([4 * dpr, 4 * dpr]); ctx.strokeStyle = "rgba(248,113,113,0.55)"; ctx.fillStyle = "rgba(248,113,113,0.05)";
    ctx.font = `${Math.round(10.5 * dpr)}px Inter, Segoe UI, sans-serif`;
    for (const poly of Object.values(scene.calibration.exclusion_polygons_nu)) {
      ctx.beginPath(); poly.forEach(([x, y], i) => { const [px, py] = f(x, y); if (i) ctx.lineTo(px, py); else ctx.moveTo(px, py); });
      ctx.closePath(); ctx.fill(); ctx.stroke();
      const cx = poly.reduce((a, p) => a + p[0], 0) / poly.length, cy = poly.reduce((a, p) => a + p[1], 0) / poly.length;
      const [lx, ly] = f(cx, cy); ctx.fillStyle = "rgba(248,113,113,0.6)"; ctx.textAlign = "center"; ctx.fillText("not analysed", lx, ly); ctx.fillStyle = "rgba(248,113,113,0.05)";
    }
    ctx.setLineDash([]); ctx.textAlign = "left";

    // selected vehicles' full recorded paths, faint dotted (travelled part is overdrawn solid each frame)
    ctx.lineCap = "round"; ctx.lineWidth = 2 * dpr; ctx.setLineDash([0.1, 6 * dpr]);
    ctx.strokeStyle = `rgba(${RGB_A},0.55)`; polyline(ctx, f, segA);
    ctx.strokeStyle = `rgba(${RGB_B},0.55)`; polyline(ctx, f, segB);
    ctx.setLineDash([]);
    staticLayer.current = off;
  }, [scene, meta, rect, event, segA, segB, size]);

  // ---------- dynamic layer ----------
  useEffect(() => {
    const cv = canvas.current, off = staticLayer.current; if (!cv || !off || !off.width || !off.height) return;
    const ctx = cv.getContext("2d")!; const dpr = window.devicePixelRatio || 1; const { f } = fit(cv.width, cv.height);
    ctx.drawImage(off, 0, 0); ctx.lineCap = "round"; ctx.lineJoin = "round";

    // other tracked vehicles: grey arrowheads with fading trails; stationary ones as small squares
    if (!frameFailed) {
      for (const seg of scene.tracks) {
        if (seg === segA || seg === segB || t < seg.t_start || t > seg.t_end) continue;
        const pos = (u: number) => positionAt(seg, u); const p = pos(t); if (!p) continue;
        const [px, py] = f(...p); const ang = seg.quality.moving ? heading(pos, t) : null;
        if (ang === null) { ctx.fillStyle = "rgba(148,163,184,0.28)"; ctx.fillRect(px - 2 * dpr, py - 2 * dpr, 4 * dpr, 4 * dpr); continue; }
        trail(ctx, f, pos, t, RGB_GREY, 2 * dpr, 0.35);
        ctx.fillStyle = "rgba(203,213,225,0.75)"; arrow(ctx, px, py, ang, 5.5 * dpr); ctx.fill();
      }
    }

    // crossing point: reticle; flashes in a vehicle's colour for 0.5 s after it arrives (observed or alternative)
    const sim = { a: simulateTime(event.t_a, segA.t_start, params.a.speed_multiplier, params.a.entry_delay),
                  b: simulateTime(event.t_b, segB.t_start, params.b.speed_multiplier, params.b.entry_delay) };
    const [cx, cy] = f(...event.point_nu);
    const flashes: string[] = [];
    for (const [w, rgb] of [["a", RGB_A], ["b", RGB_B]] as const) {
      const tObs = w === "a" ? event.t_a : event.t_b;
      if (t >= tObs && t - tObs < 0.5) flashes.push(rgb);
      if (!isObserved(params[w]) && t >= sim[w] && t - sim[w] < 0.5) flashes.push(rgb);
    }
    for (const rgb of flashes) { ctx.fillStyle = `rgba(${rgb},0.22)`; ctx.beginPath(); ctx.arc(cx, cy, 22 * dpr, 0, 7); ctx.fill(); }
    ctx.strokeStyle = "rgba(248,250,252,0.9)"; ctx.lineWidth = 1.5 * dpr; ctx.beginPath(); ctx.arc(cx, cy, 11 * dpr, 0, 7); ctx.stroke();
    ctx.beginPath();
    for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { ctx.moveTo(cx + dx * 15 * dpr, cy + dy * 15 * dpr); ctx.lineTo(cx + dx * 21 * dpr, cy + dy * 21 * dpr); }
    ctx.stroke(); ctx.fillStyle = "#F8FAFC"; ctx.beginPath(); ctx.arc(cx, cy, 2 * dpr, 0, 7); ctx.fill();

    ctx.font = `600 ${Math.round(12 * dpr)}px Inter, Segoe UI, sans-serif`;
    for (const [w, seg, col, rgb] of [["a", segA, C.a, RGB_A], ["b", segB, C.b, RGB_B]] as const) {
      const name = w.toUpperCase();
      // travelled path: solid with glow
      ctx.shadowBlur = 8 * dpr; ctx.shadowColor = col; ctx.strokeStyle = col; ctx.lineWidth = 3 * dpr;
      polyline(ctx, f, seg, -Infinity, Math.min(t, seg.t_end)); ctx.shadowBlur = 0;
      const pos = (u: number) => positionAt(seg, u);
      // alternative (retimed) ghost: dashed outline arrow + dashed trail, same path, different clock
      if (!isObserved(params[w])) {
        const gpos = (u: number) => simulatedPosition(seg, u, params[w]); const gp = gpos(t);
        if (gp) {
          ctx.setLineDash([3 * dpr, 3 * dpr]); trail(ctx, f, gpos, t, rgb, 2.5 * dpr, 0.8);
          const [gx, gy] = f(...gp); const ga = heading(gpos, t) ?? 0;
          ctx.fillStyle = `rgba(${rgb},0.25)`; arrow(ctx, gx, gy, ga, 13 * dpr); ctx.fill();
          ctx.strokeStyle = col; ctx.lineWidth = 2 * dpr; ctx.stroke(); ctx.setLineDash([]);
          ctx.fillStyle = col; ctx.fillText(`${name}′`, gx - 8 * dpr, gy + 26 * dpr);
        }
      }
      if (frameFailed) continue;
      const p = pos(t); if (!p) continue;
      const [px, py] = f(...p); const ang = heading(pos, t);
      ctx.shadowBlur = 12 * dpr; ctx.shadowColor = col; ctx.fillStyle = col;
      if (ang === null) { ctx.beginPath(); ctx.arc(px, py, 6 * dpr, 0, 7); ctx.fill(); }
      else { arrow(ctx, px, py, ang, 11 * dpr); ctx.fill(); }
      ctx.shadowBlur = 0; ctx.strokeStyle = "#070B12"; ctx.lineWidth = 1.5 * dpr; ctx.stroke();
      ctx.fillStyle = col; ctx.fillText(name, px + 12 * dpr, py - 12 * dpr);
    }
  });

  // live arrival countdowns (recorded arrival times from the event; alternative from the timing model)
  const sim = {
    a: simulateTime(event.t_a, segA.t_start, params.a.speed_multiplier, params.a.entry_delay),
    b: simulateTime(event.t_b, segB.t_start, params.b.speed_multiplier, params.b.entry_delay),
  };
  const status = (arr: number) => arr > t ? <>reaches crossing in <b className="mono">{(arr - t).toFixed(1)} s</b></> : <span className="passed">✓ passed crossing</span>;
  const rows: { key: string; name: string; col: string; arr: number; ghost: boolean }[] = [
    { key: "a", name: "A", col: C.a, arr: event.t_a, ghost: false },
    { key: "b", name: "B", col: C.b, arr: event.t_b, ghost: false },
  ];
  for (const w of ["a", "b"] as const) if (!isObserved(params[w])) rows.push({ key: w + "'", name: `${w.toUpperCase()}′`, col: w === "a" ? C.a : C.b, arr: sim[w], ghost: true });
  const simActive = rows.length > 2;

  return (
    <>
      <canvas ref={canvas} className="bev-canvas" />
      <div className="hud">
        {rows.map((r) => (
          <div key={r.key} className={"hud-row" + (r.ghost ? " ghost" : "")}>
            <span className="hud-name" style={{ color: r.col, borderColor: r.col }}>{r.name}</span>
            <span>{r.ghost && <span className="muted">alternative · </span>}{status(r.arr)}</span>
          </div>
        ))}
        <div className="hud-gap">
          gap <b className="mono">{event.gap_s.toFixed(2)} s</b> recorded
          {simActive && <> · <b className="mono alt">{Math.abs(sim.a - sim.b).toFixed(2)} s</b> alternative</>}
        </div>
      </div>
      <div className="bev-scale">grid 0.25 / 1 nu · normalized units, not metres · markers schematic</div>
    </>
  );
}
