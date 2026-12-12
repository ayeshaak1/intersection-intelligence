// Screen projection for the perception scene: the 2D road plane (nu), seen from a tilted virtual
// camera. This is only a presentation of the flat plane (a planar homography), not a 3D reconstruction.
export interface View {
  project: (x: number, y: number) => [number, number];
  /** approximate screen px per nu at a plane point (for sizing strokes and lift) */
  scaleAt: (x: number, y: number) => number;
}

export function makeView(bounds: [number, number, number, number], W: number, H: number, tiltDeg: number): View {
  const [x0, y0, x1, y1] = bounds;
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
  const span = Math.max(x1 - x0, y1 - y0);
  const th = (tiltDeg * Math.PI) / 180, D = 2.4 * span;
  const raw = (x: number, y: number): [number, number] => {
    const u = x - cx, v = y - cy;
    const Z = Math.max(0.15 * D, D - v * Math.sin(th));
    return [(u * D) / Z, (v * Math.cos(th) * D) / Z];
  };
  const corners = [[x0, y0], [x1, y0], [x0, y1], [x1, y1], [cx, y0], [cx, y1]].map(([x, y]) => raw(x, y));
  const bx0 = Math.min(...corners.map((p) => p[0])), bx1 = Math.max(...corners.map((p) => p[0]));
  const by0 = Math.min(...corners.map((p) => p[1])), by1 = Math.max(...corners.map((p) => p[1]));
  const k = Math.min(W / (bx1 - bx0), H / (by1 - by0));
  const ox = W / 2 - ((bx0 + bx1) / 2) * k, oy = H / 2 - ((by0 + by1) / 2) * k;
  const project = (x: number, y: number): [number, number] => {
    const [sx, sy] = raw(x, y);
    return [ox + sx * k, oy + sy * k];
  };
  const scaleAt = (x: number, y: number) => {
    const a = project(x - 0.05, y), b = project(x + 0.05, y);
    return Math.hypot(b[0] - a[0], b[1] - a[1]) / 0.1;
  };
  return { project, scaleAt };
}
