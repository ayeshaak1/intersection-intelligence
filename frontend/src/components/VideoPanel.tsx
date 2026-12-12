import { useEffect, useRef } from "react";
import { C } from "../colors";
import { apply, inv, mul } from "../geom";
import type { CrossingEvent, Overlay, Scene } from "../types";

interface Props {
  scene: Scene; overlay: Overlay; frame: number; t: number; event: CrossingEvent;
  videoRef: React.RefObject<HTMLVideoElement | null>; showBoxes: boolean;
}

// Original footage + the tracker's boxes for the displayed frame (video pixels: no registration needed).
// The crossing point is projected with p_image ~ inv(H_reg[t]) · H_cal_inv · p_plane only when registration succeeded.
export default function VideoPanel({ scene, overlay, frame, t, event, videoRef, showBoxes }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const reg = scene.registration.frames[frame];
  const failed = reg?.status === "failed";

  useEffect(() => {
    const cv = canvas.current; if (!cv) return;
    const rect = cv.getBoundingClientRect(); const dpr = window.devicePixelRatio || 1;
    cv.width = Math.round(rect.width * dpr); cv.height = Math.round(rect.height * dpr);
    const ctx = cv.getContext("2d")!; const s = cv.width / scene.video.width;
    ctx.clearRect(0, 0, cv.width, cv.height);
    const rows = overlay.frames[frame] ?? [];
    const hi: { who: "a" | "b"; box: number[] }[] = [];
    for (let k = 0; k < rows.length; k += 5) {
      const [id, x1, y1, x2, y2] = rows.slice(k, k + 5);
      if (id === event.track_a || id === event.track_b) { hi.push({ who: id === event.track_a ? "a" : "b", box: [x1, y1, x2, y2] }); continue; }
      if (!showBoxes) continue;
      ctx.strokeStyle = "rgba(226,232,240,0.22)"; ctx.lineWidth = 1 * dpr;
      ctx.strokeRect(x1 * s, y1 * s, (x2 - x1) * s, (y2 - y1) * s);
    }
    ctx.font = `700 ${Math.round(10 * dpr)}px ui-monospace, Consolas, monospace`;
    for (const { who, box: [x1, y1, x2, y2] } of hi) {
      const col = who === "a" ? C.a : C.b;
      ctx.strokeStyle = col; ctx.lineWidth = 2 * dpr;
      ctx.strokeRect(x1 * s, y1 * s, (x2 - x1) * s, (y2 - y1) * s);
      // compact letter tag; A above-left, B below-right so the two never stack on top of each other
      const tw = 14 * dpr, th = 13 * dpr;
      const tx = who === "a" ? x1 * s : x2 * s - tw, ty = who === "a" ? y1 * s - th - 1 * dpr : y2 * s + 1 * dpr;
      ctx.fillStyle = col; ctx.fillRect(tx, ty, tw, th);
      ctx.fillStyle = C.bg; ctx.fillText(who.toUpperCase(), tx + 4 * dpr, ty + 10 * dpr);
    }
    if (reg?.H_reg) {
      const p = apply(mul(inv(reg.H_reg), scene.calibration.H_cal_inv), event.point_nu[0], event.point_nu[1]);
      if (p) {
        const [x, y] = [p[0] * s, p[1] * s]; const r = 7 * dpr;
        ctx.strokeStyle = "rgba(248,250,252,0.9)"; ctx.lineWidth = 1.5 * dpr;
        ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.stroke();
        ctx.beginPath(); ctx.arc(x, y, 1.6 * dpr, 0, Math.PI * 2); ctx.fillStyle = "#F8FAFC"; ctx.fill();
      }
    }
  }, [scene, overlay, frame, event, reg, showBoxes]);

  return (
    <div className="view video">
      <div className="view-head">
        <span className="stage-label"><span className="num">01</span> Reconstruct <span className="muted">· AI detects and tracks vehicles in real drone footage</span></span>
        <span className="spacer" />
        <span className="tag tag-observed">RECORDED</span>
      </div>
      <div className="media">
        <video ref={videoRef} src="demo/footage.webm" muted playsInline preload="auto" />
        <canvas ref={canvas} className="overlay" />
        <div className="media-legend">
          <span><i style={{ background: C.a }} />Vehicle A #{event.track_a}</span>
          <span><i style={{ background: C.b }} />Vehicle B #{event.track_b}</span>
          <span><i className="ring" />crossing point</span>
          <span className="mono">{t.toFixed(2)} s</span>
        </div>
        {failed && <div className="banner banner-fail">Camera alignment failed for this frame · crossing point not shown</div>}
      </div>
    </div>
  );
}
