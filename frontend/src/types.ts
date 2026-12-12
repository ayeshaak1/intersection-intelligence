// Subset of scene.json schema 0.2.0 used by the dashboard (see docs/DATA_CONTRACT.md).
export type Flat3x3 = number[]; // row-major, 9 numbers

export interface Segment {
  track_id: number;
  segment_id: string;
  category: string;
  class_majority: string;
  samples: { frame: number[]; t: number[]; x: number[]; y: number[]; interpolated: boolean[]; conf: (number | null)[] };
  t_start: number;
  t_end: number;
  quality: { moving: boolean };
  review: { status: string; notes: string };
}

export interface CrossingEvent {
  event_id: string;
  segment_a: string;
  segment_b: string;
  track_a: number;
  track_b: number;
  category_a: string;
  category_b: string;
  point_nu: [number, number];
  t_a: number;
  t_b: number;
  gap_s: number;
  first: "a" | "b";
  angle_deg: number;
  n_merged: number;
  review: { track_a: string; track_b: string; both_tracks_verified: boolean; event_reviewed_on_video: boolean; evidence: string | null };
}

export interface Scene {
  schema_version: string;
  source: Record<string, string>;
  video: { width: number; height: number; fps: number; frame_count: number; duration_s: number; frame_times_s: number[] };
  registration: { frames: { frame: number; status: "reference" | "ok" | "failed"; reason: string; H_reg: Flat3x3 | null }[];
                  frame_status_counts: Record<string, number> };
  calibration: { H_cal: Flat3x3; H_cal_inv: Flat3x3; exclusion_polygons_nu: Record<string, [number, number][]>; assumption: string; units: string };
  tracks: Segment[];
  events: CrossingEvent[];
  events_definition: string;
  simulation: { model: string; speed_multiplier_range: [number, number]; entry_delay_range_s: [number, number]; assumptions: string[] };
}

export interface Overlay { frames: number[][] }
export interface BirdseyeMeta { bounds_nu: [number, number, number, number]; px_per_nu: number }

export interface SimParams { speed_multiplier: number; entry_delay: number }
export const OBSERVED: SimParams = { speed_multiplier: 1, entry_delay: 0 };
