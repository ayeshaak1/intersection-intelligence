import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import BirdsEye from "./components/BirdsEye";
import EventPicker from "./components/EventPicker";
import ScenarioPanel from "./components/ScenarioPanel";
import Timeline from "./components/Timeline";
import VideoPanel from "./components/VideoPanel";
import { C } from "./colors";
import { floorIndex, isObserved, simulateEvent } from "./sim";
import { OBSERVED, type BirdseyeMeta, type Overlay, type Scene, type SimParams } from "./types";

interface Data { scene: Scene; overlay: Overlay; meta: BirdseyeMeta }

async function loadData(): Promise<Data> {
  const get = (p: string) => fetch(p).then((r) => { if (!r.ok) throw new Error(`${p}: ${r.status}`); return r.json(); });
  const [scene, overlay, meta] = await Promise.all([get("demo/scene.json"), get("demo/overlay.json"), get("demo/birdseye.json")]);
  return { scene, overlay, meta };
}

const DEFAULT_EVENT = "E002";

export default function App() {
  const [data, setData] = useState<Data | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { loadData().then(setData).catch((e) => setError(String(e))); }, []);
  if (error) return <div className="loading">Could not load demo data: {error}. Run scripts/prepare_demo_assets.py first.</div>;
  if (!data) return <div className="loading">Loading scene…</div>;
  if (data.scene.events.length === 0) return <div className="loading">This scene has no crossing events, so there is no timing experiment to show. <a href="#/">Back to the perception view</a></div>;
  return <Dashboard {...data} />;
}

function Dashboard({ scene, overlay, meta }: Data) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [rate, setRate] = useState(1);
  const [eventId, setEventId] = useState(DEFAULT_EVENT);
  const [params, setParams] = useState<{ a: SimParams; b: SimParams }>({ a: OBSERVED, b: OBSERVED });
  const [editing, setEditing] = useState<"a" | "b">("b");
  const [view, setView] = useState<"focus" | "full">("focus");
  const [showBoxes, setShowBoxes] = useState(true);

  const times = scene.video.frame_times_s;
  const fps = scene.video.fps;
  const duration = scene.video.duration_s;
  const frame = Math.max(0, floorIndex(times, t + 0.002));
  const frameFailed = scene.registration.frames[frame]?.status === "failed";

  const segById = useMemo(() => new Map(scene.tracks.map((s) => [s.segment_id, s])), [scene]);
  const event = scene.events.find((e) => e.event_id === eventId) ?? scene.events[0];
  const segA = segById.get(event.segment_a)!, segB = segById.get(event.segment_b)!;
  const simActive = !isObserved(params.a) || !isObserved(params.b);
  const sim = simulateEvent(event, segA.t_start, segB.t_start, params.a, params.b);

  const failedRuns = useMemo(() => {
    const runs: [number, number][] = []; let start = -1;
    scene.registration.frames.forEach((f, i) => {
      if (f.status === "failed" && start < 0) start = i;
      if (f.status !== "failed" && start >= 0) { runs.push([times[start], times[i - 1] + 1 / fps]); start = -1; }
    });
    if (start >= 0) runs.push([times[start], duration]);
    return runs;
  }, [scene, times, fps, duration]);

  // Video is the master clock. requestVideoFrameCallback reports the exact media time of each
  // presented frame, so overlays stay frame-accurate; 'seeked'/'timeupdate' cover paused seeks.
  useEffect(() => {
    const v = videoRef.current; if (!v) return;
    let handle = 0;
    const hasRVFC = "requestVideoFrameCallback" in v;
    const onFrame = (_: number, m: VideoFrameCallbackMetadata) => { setT(m.mediaTime); handle = v.requestVideoFrameCallback(onFrame); };
    if (hasRVFC) handle = v.requestVideoFrameCallback(onFrame);
    const sync = () => setT(v.currentTime);
    const onPlay = () => setPlaying(true), onPause = () => setPlaying(false);
    v.addEventListener("seeked", sync); v.addEventListener("timeupdate", sync);
    v.addEventListener("play", onPlay); v.addEventListener("pause", onPause); v.addEventListener("ended", onPause);
    return () => {
      if (hasRVFC) v.cancelVideoFrameCallback(handle);
      v.removeEventListener("seeked", sync); v.removeEventListener("timeupdate", sync);
      v.removeEventListener("play", onPlay); v.removeEventListener("pause", onPause); v.removeEventListener("ended", onPause);
    };
  }, []);

  const seek = useCallback((s: number) => {
    const v = videoRef.current; if (!v) return;
    v.currentTime = Math.max(0, Math.min(duration - 0.01, s)); setT(v.currentTime);
  }, [duration]);
  const jumpToEvent = useCallback(() => seek(Math.min(event.t_a, event.t_b) - 3), [seek, event]);
  const toggle = useCallback(() => { const v = videoRef.current; if (v) (v.paused ? v.play() : v.pause()); }, []);
  const step = (n: number) => { videoRef.current?.pause(); seek(times[Math.max(0, Math.min(times.length - 1, frame + n))] + 0.001); };

  useEffect(() => { if (videoRef.current) videoRef.current.playbackRate = rate; }, [rate]);
  // selecting an event resets the simulation and cues playback 3 s before the first arrival
  useEffect(() => { setParams({ a: OBSERVED, b: OBSERVED }); jumpToEvent(); }, [eventId]); // eslint-disable-line
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).tagName === "SELECT") return;
      if (e.code === "Space") { e.preventDefault(); toggle(); }
    };
    window.addEventListener("keydown", onKey); return () => window.removeEventListener("keydown", onKey);
  }, [toggle]);

  return (
    <div className="app">
      <header>
        <div className="brand"><span className="logo" /> INTERSECTION INTELLIGENCE</div>
        <div className="tagline">Reconstruct · Replay · Rewrite</div>
        <span className="spacer" />
        <div className="meta">Timing lab · reference scene: Villahermosa, Mexico · {scene.source.license} · <a href="#/">← Perception view</a></div>
      </header>

      <section className="hero">
        <div>
          <h1>What if two seconds could change everything?</h1>
          <p className="lede">Reconstruct real-world traffic using AI. Explore intersecting vehicle paths and simulate how small
            changes in timing could alter their interactions.</p>
        </div>
        <EventPicker events={scene.events} selected={event.event_id} onSelect={setEventId} />
      </section>

      <section className="stage">
        <VideoPanel scene={scene} overlay={overlay} frame={frame} t={t} event={event} videoRef={videoRef} showBoxes={showBoxes} />
        <div className="view bev">
          <div className="view-head">
            <span className="stage-label">Computed scene <span className="muted">· tracked vehicles on the top-down road plane</span></span>
            <span className="spacer" />
            {simActive && <span className="tag tag-sim">+ ALTERNATIVE</span>}
            <span className="tag tag-observed">OBSERVED</span>
            <div className="seg-toggle small">
              <button className={view === "focus" ? "on" : ""} onClick={() => setView("focus")}>Interaction</button>
              <button className={view === "full" ? "on" : ""} onClick={() => setView("full")}>Whole junction</button>
            </div>
          </div>
          <div className="media">
            <BirdsEye scene={scene} meta={meta} t={t} frameFailed={frameFailed} event={event} segA={segA} segB={segB} params={params} view={view} />
            <div className="media-legend">
              <span><i className="tri" style={{ borderLeftColor: C.a }} />Vehicle A</span>
              <span><i className="tri" style={{ borderLeftColor: C.b }} />Vehicle B</span>
              <span><i className="tri ghost" />alternative (dashed)</span>
              <span className="muted"><i className="tri" style={{ borderLeftColor: "#CBD5E1" }} />other vehicles</span>
              <span className="muted"><i className="corr" />observed corridors</span>
            </div>
            {frameFailed && <div className="banner banner-fail">Reconstruction unavailable · camera alignment failed during the drone’s zoom · no positions shown</div>}
          </div>
        </div>
      </section>

      <section className="transport">
        <button className="btn play" onClick={toggle}>{playing ? "❚❚ Pause" : "▶ Play"}</button>
        <button className="btn" onClick={jumpToEvent}>⤺ Replay interaction</button>
        <div className="seg-toggle small">
          {[0.25, 0.5, 1].map((r) => <button key={r} className={rate === r ? "on" : ""} onClick={() => setRate(r)}>{r}×</button>)}
        </div>
        <button className="btn icon" onClick={() => step(-1)} title="previous frame">◀︎</button>
        <button className="btn icon" onClick={() => step(1)} title="next frame">▶︎</button>
        <div className="tl-wrap">
          <Timeline duration={duration} t={t} failedRuns={failedRuns} events={scene.events} event={event}
                    sim={simActive ? sim : null} onSeek={seek} onSelect={setEventId} />
        </div>
        <span className="mono clock">{t.toFixed(2)}<span className="muted"> / {duration.toFixed(1)} s</span></span>
      </section>

      <ScenarioPanel scene={scene} event={event} segA={segA} segB={segB} params={params} editing={editing}
                     setEditing={setEditing} setParam={(w, p) => setParams((s) => ({ ...s, [w]: p }))}
                     reset={() => setParams({ a: OBSERVED, b: OBSERVED })} sim={sim} simActive={simActive} />

      <footer>
        <div className="foot-line">
          <span><b>Footage:</b> “{scene.source.title}” by {scene.source.author}, Wikimedia Commons,{" "}
            <a href={scene.source.license_url} target="_blank" rel="noreferrer">{scene.source.license}</a>; overlays and reconstruction are derived works under the same licence.</span>
          <span className="muted">Motivated by proactive traffic-safety analysis. This prototype explores timing only; it does not predict accidents or score risk.</span>
        </div>
        <details className="method">
          <summary>Method, assumptions &amp; limitations</summary>
          <div className="method-grid">
            <div>
              <h4>Pipeline</h4>
              <ul>
                <li>Detection: YOLO11n, pretrained on COCO (not trained by us); tracking: ByteTrack.</li>
                <li>Drone drift removed per frame (ORB features + RANSAC homography). {scene.registration.frame_status_counts.failed} of {scene.video.frame_count} frames could not be aligned (zoom) and have no reconstruction.</li>
                <li>Road plane from a vanishing-point calibration with an assumed focal length: <b>normalized units, not metres</b>.</li>
                <li>Box centre used as the vehicle position; paths split at gaps, smoothed (Savitzky–Golay).</li>
              </ul>
              <label className="check"><input type="checkbox" checked={showBoxes} onChange={(e) => setShowBoxes(e.target.checked)} /> show all tracker boxes on the footage</label>
            </div>
            <div>
              <h4>Alternative scenario model</h4>
              <p className="mono formula">t′ = t₀ + (t − t₀) / k + d</p>
              <p className="muted">t₀ = when the vehicle entered the scene, k = relative speed, d = entry-time shift. The vehicle’s whole recorded motion is
                 rescaled in time; its path stays the same.</p>
              <ul>{scene.simulation.assumptions.map((a) => <li key={a}>{a}</li>)}</ul>
            </div>
            <div>
              <h4>Limitations</h4>
              <ul>
                <li>Arrival-time gaps are observed point-arrival times, not post-encroachment time, time-to-collision or a safety score.</li>
                <li>Interactions 1–3 were checked by hand on annotated video; the other detections were not.</li>
                <li>Track IDs are anonymous and are not verified vehicle counts. No plates or faces are analysed.</li>
                <li>Positions are bounding-box centres, not road-contact points (median offset ≈ 0.09 nu). This bias differs per vehicle, so it can shift both the crossing location and the arrival-time gaps.</li>
                <li>Tracks are fragmented (173 moving segments, median 3.1 s): a vehicle can appear or vanish mid-road in the computed scene. No stitching is applied.</li>
                <li>The computed scene uses normalized units, not metres. Corridors are blurred observed positions, not surveyed road edges. Markers are schematic, not vehicle sizes.</li>
              </ul>
              <p className="muted mono small">scene schema v{scene.schema_version} · {scene.video.frame_count} frames @ {fps.toFixed(2)} fps · frame {frame}</p>
            </div>
          </div>
        </details>
      </footer>
    </div>
  );
}
