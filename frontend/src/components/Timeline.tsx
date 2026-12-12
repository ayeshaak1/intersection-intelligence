import { useRef } from "react";
import { C } from "../colors";
import type { CrossingEvent } from "../types";
import type { SimResult } from "../sim";

interface Props {
  duration: number; t: number; failedRuns: [number, number][]; events: CrossingEvent[];
  event: CrossingEvent; sim: SimResult | null; onSeek: (t: number) => void; onSelect: (id: string) => void;
}

const W = 1000; // SVG user units; scaled to the container width

export default function Timeline({ duration, t, failedRuns, events, event, sim, onSeek, onSelect }: Props) {
  const svg = useRef<SVGSVGElement>(null);
  const X = (s: number) => (s / duration) * W;
  const seekFrom = (e: React.PointerEvent) => {
    const r = svg.current!.getBoundingClientRect();
    onSeek(Math.max(0, Math.min(duration, ((e.clientX - r.left) / r.width) * duration)));
  };
  const diamond = (x: number, y: number, col: string, hollow: boolean) => (
    <path d={`M${x} ${y - 6} L${x + 5} ${y} L${x} ${y + 6} L${x - 5} ${y} Z`} fill={hollow ? C.bg : col} stroke={col}
          strokeWidth={1.5} strokeDasharray={hollow ? "2 1.5" : undefined} vectorEffect="non-scaling-stroke" />
  );
  const bracket = (x1: number, x2: number, y: number, dashed: boolean, label: string) => (
    <g>
      <line x1={Math.min(x1, x2)} x2={Math.max(x1, x2)} y1={y} y2={y} stroke={C.muted} strokeDasharray={dashed ? "4 3" : undefined} vectorEffect="non-scaling-stroke" />
      <text x={Math.max(x1, x2) + 10} y={y + 3.5} className="tl-label">{label}</text>
    </g>
  );
  return (
    <svg ref={svg} className="timeline" viewBox={`0 0 ${W} 74`} preserveAspectRatio="none"
         onPointerDown={(e) => { (e.target as Element).setPointerCapture?.(e.pointerId); seekFrom(e); }}
         onPointerMove={(e) => e.buttons === 1 && seekFrom(e)}>
      <rect x={0} y={8} width={W} height={58} fill="#0F1621" />
      {failedRuns.map(([a, b], i) => (
        <rect key={i} x={X(a)} y={8} width={Math.max(X(b) - X(a), 0.6)} height={58} fill="url(#hatch)" />
      ))}
      <defs>
        <pattern id="hatch" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <rect width="5" height="5" fill="rgba(248,113,113,0.08)" /><line x1="0" y1="0" x2="0" y2="5" stroke="rgba(248,113,113,0.35)" strokeWidth="1.5" />
        </pattern>
      </defs>
      {Array.from({ length: Math.floor(duration) + 1 }, (_, s) => (
        <g key={s}>
          <line x1={X(s)} x2={X(s)} y1={60} y2={s % 5 ? 63 : 66} stroke={C.line} vectorEffect="non-scaling-stroke" />
          {s % 5 === 0 && <text x={X(s) + 2} y={73} className="tl-tick">{s}s</text>}
        </g>
      ))}
      {events.map((e) => (
        <line key={e.event_id} x1={X(Math.min(e.t_a, e.t_b))} x2={X(Math.min(e.t_a, e.t_b))} y1={52} y2={58}
              stroke={e.event_id === event.event_id ? C.cross : "rgba(123,139,163,0.6)"} vectorEffect="non-scaling-stroke"
              style={{ cursor: "pointer" }} onPointerDown={(ev) => { ev.stopPropagation(); onSelect(e.event_id); }} />
      ))}
      {bracket(X(event.t_a), X(event.t_b), 22, false, `original gap ${event.gap_s.toFixed(2)} s`)}
      {diamond(X(event.t_a), 22, C.a, false)}{diamond(X(event.t_b), 22, C.b, false)}
      {sim && <>
        {bracket(X(sim.t_a), X(sim.t_b), 40, true, `alternative gap ${sim.gap_s.toFixed(2)} s`)}
        {diamond(X(sim.t_a), 40, C.a, true)}{diamond(X(sim.t_b), 40, C.b, true)}
      </>}
      <line x1={X(t)} x2={X(t)} y1={4} y2={66} stroke={C.cross} strokeWidth={1.5} vectorEffect="non-scaling-stroke" />
    </svg>
  );
}
