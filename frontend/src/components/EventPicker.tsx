import type { CrossingEvent } from "../types";

interface Props { events: CrossingEvent[]; selected: string; onSelect: (id: string) => void }

// The three video-reviewed interactions are primary; other detections are tucked into a native <details>.
export default function EventPicker({ events, selected, onSelect }: Props) {
  const reviewed = events.filter((e) => e.review.event_reviewed_on_video);
  const others = events.filter((e) => !e.review.event_reviewed_on_video);
  return (
    <div className="picker">
      <div className="stage-label"><span className="num">02</span> Understand <span className="muted">· pick a moment where two vehicle paths cross</span></div>
      <div className="chips">
        {reviewed.map((e, i) => (
          <button key={e.event_id} className={`chip ${e.event_id === selected ? "on" : ""}`} onClick={() => onSelect(e.event_id)}>
            <span className="chip-title">Interaction {i + 1}</span>
            <span className="chip-sub mono">{e.gap_s.toFixed(2)} s apart · #{e.track_a} × #{e.track_b}</span>
          </button>
        ))}
        <details className="others">
          <summary>{others.length} more detections <span className="muted">(not manually reviewed)</span></summary>
          <div className="others-list">
            {others.map((e) => (
              <button key={e.event_id} className={e.event_id === selected ? "on" : ""} onClick={() => onSelect(e.event_id)}>
                <span className="mono">{e.event_id}</span> #{e.track_a} × #{e.track_b} <span className="mono muted">{e.gap_s.toFixed(2)} s</span>
              </button>
            ))}
          </div>
        </details>
      </div>
    </div>
  );
}
