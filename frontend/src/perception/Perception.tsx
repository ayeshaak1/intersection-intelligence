import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { floorIndex } from "../sim";
import type { Overlay, Scene } from "../types";
import { drawMap, drawVehicles, mapToPlane, type TracedMap } from "./drawScene";
import { buildTracks } from "./vehicles";
import { makeView } from "./view";
import "./perception.css";

const BASE = "demo/taiwan/";
type Mode = "footage" | "detections" | "scene";
const MODES: { id: Mode; label: string; key: string; caption: string }[] = [
  { id: "footage", label: "Original footage", key: "1", caption: "Ordinary drone footage of a real intersection" },
  { id: "detections", label: "AI detection & tracking", key: "2", caption: "YOLO11n detects road users · ByteTrack keeps an anonymous ID per vehicle" },
  { id: "scene", label: "Perception scene", key: "3", caption: "AI-tracked vehicles projected onto a schematic road map." },
];
const TILT_DEG = 32;

interface Data { scene: Scene; overlay: Overlay; map: TracedMap }

export default function PerceptionApp() {
  const [data, setData] = useState<Data | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    const get = (p: string) => fetch(BASE + p).then((r) => { if (!r.ok) throw new Error(`${p}: ${r.status}`); return r.json(); });
    Promise.all([get("scene.json"), get("overlay.json"), get("map.json")])
      .then(([scene, overlay, map]) => setData({ scene, overlay, map })).catch((e) => setError(String(e)));
  }, []);
  if (error) return <div className="pv-loading">Could not load the Taiwan scene: {error}. Run scripts/prepare_demo_assets.py configs/taiwan.json taiwan.</div>;
  if (!data) return <div className="pv-loading">Loading scene…</div>;
  return <Perception {...data} />;
}

function useSize(ref: React.RefObject<HTMLElement | null>) {
  const [size, setSize] = useState({ w: 0, h: 0 });
  useEffect(() => {
    const el = ref.current; if (!el) return;
    const ro = new ResizeObserver(([e]) => setSize({ w: e.contentRect.width, h: e.contentRect.height }));
    ro.observe(el); return () => ro.disconnect();
  }, [ref]);
  return size;
}

function Perception({ scene, overlay, map }: Data) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const sceneCv = useRef<HTMLCanvasElement>(null);
  const detCv = useRef<HTMLCanvasElement>(null);
  const [mode, setMode] = useState<Mode>("scene");
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [info, setInfo] = useState(false);
  const [drag, setDrag] = useState<number | null>(null); // slider value while the user drags (video seeks lag behind)
  const { w, h } = useSize(stageRef);
  const dpr = window.devicePixelRatio || 1;

  const times = scene.video.frame_times_s, fps = scene.video.fps, duration = scene.video.duration_s;
  const frame = Math.max(0, floorIndex(times, t + 0.002));
  const tracks = useMemo(() => buildTracks(scene, overlay), [scene, overlay]);
  const movingIds = useMemo(() => new Set(tracks.filter((k) => k.movingTrack).map((k) => k.seg.track_id)), [tracks]);
  const plane = useMemo(() => mapToPlane(map, scene.calibration.H_cal), [map, scene]);

  // Framing: the extent of computed vehicle positions (2nd-98th percentile) plus a margin.
  const bounds = useMemo<[number, number, number, number]>(() => {
    const xs = scene.tracks.flatMap((s) => s.samples.x).sort((a, b) => a - b);
    const ys = scene.tracks.flatMap((s) => s.samples.y).sort((a, b) => a - b);
    const q = (a: number[], p: number) => a[Math.floor(p * (a.length - 1))];
    return [q(xs, 0.02) - 0.22, q(ys, 0.02) - 0.15, q(xs, 0.98) + 0.22, q(ys, 0.98) + 0.12];
  }, [scene]);
  const W = Math.round(w * dpr), H = Math.round(h * dpr);
  const view = useMemo(() => (W > 0 && H > 0 ? makeView(bounds, W, H * 0.96, TILT_DEG) : null), [bounds, W, H]);
  const mapBitmap = useMemo(() => {
    if (!view) return null;
    const c = document.createElement("canvas"); c.width = W; c.height = H;
    drawMap(c.getContext("2d")!, W, H, plane, view, dpr); return c;
  }, [view, plane, W, H, dpr]);

  // Video = master clock (also while hidden behind the scene). requestVideoFrameCallback gives the
  // exact media time of each presented frame; seeked/timeupdate cover paused scrubbing.
  useEffect(() => {
    const v = videoRef.current; if (!v) return;
    let handle = 0;
    const rvfc = "requestVideoFrameCallback" in v;
    const onFrame = (_: number, m: VideoFrameCallbackMetadata) => { setT(m.mediaTime); handle = v.requestVideoFrameCallback(onFrame); };
    if (rvfc) handle = v.requestVideoFrameCallback(onFrame);
    const sync = () => setT(v.currentTime);
    const on = () => setPlaying(true), off = () => setPlaying(false);
    v.addEventListener("seeked", sync); v.addEventListener("timeupdate", sync);
    v.addEventListener("play", on); v.addEventListener("pause", off); v.addEventListener("ended", off);
    return () => {
      if (rvfc) v.cancelVideoFrameCallback(handle);
      v.removeEventListener("seeked", sync); v.removeEventListener("timeupdate", sync);
      v.removeEventListener("play", on); v.removeEventListener("pause", off); v.removeEventListener("ended", off);
    };
  }, []);

  const toggle = useCallback(() => { const v = videoRef.current; if (!v) return; if (v.paused) { if (v.ended) v.currentTime = 0; void v.play(); } else v.pause(); }, []);
  const replay = useCallback(() => { const v = videoRef.current; if (!v) return; v.currentTime = 0; void v.play(); }, []);
  const seek = useCallback((s: number) => { const v = videoRef.current; if (v) v.currentTime = Math.min(Math.max(0, s), duration); }, [duration]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement && e.target.type !== "range") return;
      if (e.code === "Space") { e.preventDefault(); toggle(); }
      const m = MODES.find((x) => x.key === e.key); if (m) setMode(m.id);
      if (e.key === "ArrowRight") seek((videoRef.current?.currentTime ?? 0) + 1 / fps);
      if (e.key === "ArrowLeft") seek((videoRef.current?.currentTime ?? 0) - 1 / fps);
    };
    window.addEventListener("keydown", onKey); return () => window.removeEventListener("keydown", onKey);
  }, [toggle, seek, fps]);

  // Perception scene
  useEffect(() => {
    const cv = sceneCv.current; if (!cv || !view || !mapBitmap) return;
    if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
    const ctx = cv.getContext("2d")!;
    ctx.drawImage(mapBitmap, 0, 0);
    drawVehicles(ctx, view, tracks, { frame, fps }, dpr);
  }, [view, mapBitmap, tracks, frame, fps, W, H, dpr]);

  // Detection overlay on the footage (video pixels -> displayed, letterboxed video rect)
  useEffect(() => {
    const cv = detCv.current; if (!cv || W === 0) return;
    if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
    const ctx = cv.getContext("2d")!; ctx.clearRect(0, 0, W, H);
    if (mode !== "detections") return;
    const s = Math.min(W / scene.video.width, H / scene.video.height);
    const ox = (W - scene.video.width * s) / 2, oy = (H - scene.video.height * s) / 2;
    const rows = overlay.frames[frame] ?? [];
    ctx.font = `700 ${Math.round(12 * dpr)}px ui-monospace, Consolas, monospace`; ctx.textBaseline = "middle";
    for (let k = 0; k < rows.length; k += 5) {
      const [id, x1, y1, x2, y2] = rows.slice(k, k + 5);
      const X1 = ox + x1 * s, Y1 = oy + y1 * s, X2 = ox + x2 * s, Y2 = oy + y2 * s;
      const moving = movingIds.has(id);
      const col = moving ? "#4CC9FF" : "rgba(226,232,240,0.9)";
      ctx.fillStyle = moving ? "rgba(56,189,248,0.16)" : "rgba(226,232,240,0.07)"; ctx.fillRect(X1, Y1, X2 - X1, Y2 - Y1);
      ctx.strokeStyle = moving ? "rgba(76,201,255,0.55)" : "rgba(226,232,240,0.35)"; ctx.lineWidth = 1 * dpr; ctx.strokeRect(X1, Y1, X2 - X1, Y2 - Y1);
      // corner brackets
      const c = Math.min(12 * dpr, (X2 - X1) / 3, (Y2 - Y1) / 3);
      ctx.strokeStyle = col; ctx.lineWidth = (moving ? 3 : 2) * dpr; ctx.beginPath();
      for (const [px, py, dx, dy] of [[X1, Y1, 1, 1], [X2, Y1, -1, 1], [X1, Y2, 1, -1], [X2, Y2, -1, -1]]) {
        ctx.moveTo(px + dx * c, py); ctx.lineTo(px, py); ctx.lineTo(px, py + dy * c);
      }
      ctx.stroke();
      const txt = `#${id}`, tw = ctx.measureText(txt).width + 10 * dpr, th = 17 * dpr;
      ctx.fillStyle = moving ? "rgba(76,201,255,0.95)" : "rgba(15,23,42,0.85)"; ctx.fillRect(X1, Y1 - th, tw, th);
      ctx.fillStyle = moving ? "#06121E" : "#E2E8F0"; ctx.fillText(txt, X1 + 4 * dpr, Y1 - th / 2 + 0.5 * dpr);
    }
  }, [mode, frame, overlay, movingIds, scene, W, H, dpr]);

  const current = MODES.find((m) => m.id === mode)!;
  const src = scene.source as Record<string, string>;
  return (
    <div className="pv">
      <div className="pv-stage" ref={stageRef}>
        <video ref={videoRef} src={BASE + "footage.mp4"} muted playsInline preload="auto" className="pv-video" onClick={toggle} />
        <canvas ref={detCv} className={`pv-layer ${mode === "detections" ? "on" : ""}`} onClick={toggle} />
        <canvas ref={sceneCv} className={`pv-layer pv-scene ${mode === "scene" ? "on" : ""}`} onClick={toggle} />
      </div>

      <header className="pv-top">
        <div className="pv-title">
          <div className="pv-kicker">Intersection Intelligence</div>
          <h1>What if every traffic camera could see the world like a self-driving car?</h1>
          <div className="pv-caption" key={mode}>{current.caption}</div>
        </div>
        <nav className="pv-modes" aria-label="View">
          {MODES.map((m) => (
            <button key={m.id} className={m.id === mode ? "on" : ""} onClick={() => setMode(m.id)} title={`Key ${m.key}`}>
              <span className="k">{m.key}</span>{m.label}
            </button>
          ))}
        </nav>
      </header>

      {mode === "scene" && (
        <div className="pv-legend">
          <span><i className="lg-car moving" />Tracked vehicle that moved</span>
          <span><i className="lg-car" />Stationary in this clip</span>
          <span><i className="lg-car dashed" />Front not determined</span>
          <span><i className="lg-trail" />Last 2.5 s of path</span>
        </div>
      )}

      <footer className="pv-bar">
        <button className="pv-btn" onClick={toggle} aria-label={playing ? "Pause" : "Play"}>{playing ? "❚❚" : "▶"}</button>
        <button className="pv-btn ghost" onClick={replay} aria-label="Replay">↺</button>
        <input className="pv-scrub" type="range" min={0} max={duration} step="any" value={drag ?? Math.min(t, duration)}
               onPointerDown={() => setDrag(Math.min(t, duration))} onPointerUp={() => setDrag(null)} onBlur={() => setDrag(null)}
               onChange={(e) => { const v = Number(e.target.value); if (drag !== null) setDrag(v); seek(v); }} aria-label="Timeline"
               style={{ ["--p" as string]: `${(100 * (drag ?? Math.min(t, duration))) / duration}%` }} />
        <span className="pv-time">{t.toFixed(2)} / {duration.toFixed(2)} s</span>
        <button className={`pv-btn ghost text ${info ? "on" : ""}`} onClick={() => setInfo((v) => !v)}>About this view</button>
        <a className="pv-btn ghost text" href="#/timing-lab">Timing lab →</a>
      </footer>

      {info && (
        <aside className="pv-info">
          <h2>What you are seeing</h2>
          <ul>
            <li><b>Computed:</b> every vehicle position and trail comes from the pipeline: YOLO11n detection, ByteTrack tracking, camera-motion compensation and a road-plane projection of the footage.</li>
            <li><b>Stylized:</b> the road map was traced by hand from this calibrated footage for this single intersection. It is a schematic, not a measured survey.</li>
            <li><b>Schematic vehicles:</b> body shapes and sizes are illustrative, not measured. Heading comes from each vehicle's own movement. Vehicles with no movement history are aligned to their detection box and drawn with a dashed outline, because their front is not determined.</li>
            <li><b>Estimated calibration:</b> normalized units, not metres. The focal length is estimated, not measured. Box-centre positions can shift paths slightly. The tilt is a presentation of the flat road plane, not a 3D reconstruction.</li>
            <li><b>Honest gaps:</b> vehicles appear only while they are tracked, and detection misses some of them. Dropouts of up to 5 frames (about 0.17 s) are bridged by straight-line interpolation (0.2% of positions in this scene). Longer gaps split the track and are not filled. IDs are anonymous tracker IDs, not verified vehicle counts.</li>
            <li><b>No timing events here:</b> this clip contains no crossing paths that meet the event criteria. The timing what-if experiment runs on a separate reference scene (Timing lab).</li>
          </ul>
          <p className="pv-credit">Footage: “{src.title}” by {src.author}, <a href={src.url} target="_blank" rel="noreferrer">Pexels</a> ({src.license}).</p>
        </aside>
      )}
      <div className="pv-attrib">Footage: {src.author} · Pexels</div>
    </div>
  );
}
