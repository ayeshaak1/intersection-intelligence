import { C } from "../colors";
import type { SimResult } from "../sim";
import type { CrossingEvent, Scene, Segment, SimParams } from "../types";

interface Props {
  scene: Scene; event: CrossingEvent; segA: Segment; segB: Segment;
  params: { a: SimParams; b: SimParams }; editing: "a" | "b"; setEditing: (w: "a" | "b") => void;
  setParam: (who: "a" | "b", p: SimParams) => void; reset: () => void; sim: SimResult; simActive: boolean;
}

const s2 = (v: number) => v.toFixed(2);
const signed = (v: number) => (Math.abs(v) < 0.005 ? "0.0 s" : `${v > 0 ? "+" : "−"}${Math.abs(v).toFixed(1)} s`);
const deltaTxt = (v: number) => (Math.abs(v) < 0.005 ? "no change" : `${v > 0 ? "+" : "−"}${Math.abs(v).toFixed(2)} s`);

export default function ScenarioPanel(p: Props) {
  const { scene, event: e, segA, segB, params, editing, sim, simActive } = p;
  const [kMin, kMax] = scene.simulation.speed_multiplier_range;
  const [dMin, dMax] = scene.simulation.entry_delay_range_s;
  const cur = params[editing];
  const name = (w: "a" | "b") => <span style={{ color: w === "a" ? C.a : C.b }}>Vehicle {w.toUpperCase()}</span>;
  const id = (w: "a" | "b") => `#${w === "a" ? e.track_a : e.track_b}`;

  const card = (kind: "original" | "alternative", ta: number, tb: number, gap: number, first: "a" | "b") => (
    <div className={`scenario ${kind}`}>
      <div className="scenario-head">
        <span className="scenario-name">{kind === "original" ? "Original scenario" : "Alternative scenario"}</span>
        <span className={`tag ${kind === "original" ? "tag-observed" : "tag-sim"}`}>{kind === "original" ? "OBSERVED" : "SIMULATED"}</span>
      </div>
      <div className="gap-big mono">{s2(gap)}<span> s</span></div>
      <div className="gap-caption">between arrivals at the crossing point</div>
      <div className="arrivals">
        <div>{name("a")} <span className="mono">{s2(ta)} s</span></div>
        <div>{name("b")} <span className="mono">{s2(tb)} s</span></div>
        <div className="muted">{name(first)} reaches it first</div>
      </div>
    </div>
  );

  return (
    <section className="rewrite">
      <div className="controls-col">
        <div className="stage-label"><span className="num">03</span> Rewrite <span className="muted">· change one vehicle’s timing and compare</span></div>
        <div className="vehicle-toggle">
          {(["a", "b"] as const).map((w) => (
            <button key={w} className={editing === w ? `on ${w}` : ""} onClick={() => p.setEditing(w)}>
              Vehicle {w.toUpperCase()} <span className="mono muted">{id(w)}</span>
            </button>
          ))}
        </div>
        <label className="slider">
          <span>Speed</span><span className="mono val">{cur.speed_multiplier.toFixed(2)}×</span>
          <input type="range" min={Math.log2(kMin)} max={Math.log2(kMax)} step={0.01} value={Math.log2(cur.speed_multiplier)}
                 onChange={(ev) => p.setParam(editing, { ...cur, speed_multiplier: Math.round(2 ** Number(ev.target.value) * 20) / 20 })} />
          <span className="ends"><span>slower</span><span>as recorded</span><span>faster</span></span>
        </label>
        <label className="slider">
          <span>Entry time</span><span className="mono val">{signed(cur.entry_delay)}</span>
          <input type="range" min={dMin} max={dMax} step={0.1} value={cur.entry_delay}
                 onChange={(ev) => p.setParam(editing, { ...cur, entry_delay: Math.round(Number(ev.target.value) * 10) / 10 })} />
          <span className="ends"><span>enters earlier</span><span>as recorded</span><span>enters later</span></span>
        </label>
        <div className="row">
          <span className="hint">{simActive ? <>Adjusting {name(editing)} from its entry at {s2(editing === "a" ? segA.t_start : segB.t_start)} s.</>
                                             : <>Try it: make {name("b")} <b>1.5× faster</b> or enter <b>2 s earlier</b>.</>}</span>
          <span className="spacer" />
          <button className="btn" onClick={p.reset} disabled={!simActive}>Reset</button>
        </div>
      </div>

      {card("original", e.t_a, e.t_b, e.gap_s, e.first)}
      <div className="delta-col">
        <span className={`delta mono ${simActive ? "live" : ""}`}>{deltaTxt(sim.gap_s - e.gap_s)}</span>
        <span className="arrow">→</span>
        {sim.order_changed ? <span className="tag tag-warn">ARRIVAL ORDER FLIPPED</span> : <span className="tag">SAME ORDER</span>}
      </div>
      {card("alternative", sim.t_a, sim.t_b, sim.gap_s, sim.first)}

      <div className="explain">
        <h4>What the numbers mean</h4>
        <p>The <b>arrival-time gap</b> is how many seconds apart the two vehicles reached the point where their paths cross.
           A smaller gap means they used the same spot closer together in time.</p>
        <p className="muted">The alternative scenario replays the same paths with your timing change. Other road users don’t react,
           so this explores timing sensitivity. It does not predict collisions or measure risk.</p>
      </div>
    </section>
  );
}
