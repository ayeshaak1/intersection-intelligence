# Data contract — `scene.json` (schema 0.1.0, DRAFT)

Produced by `src/export.py` (`python -m src.process_video <config> --stages export`) at
`outputs/<scene>/scene.json`. Consumed by the Phase 3 static dashboard. The schema is a
draft: fields may change until Phase 3, and `schema_version` follows semver (a breaking change
bumps the major version once the contract is frozen).

## Units and conventions

| Quantity | Unit | Notes |
|---|---|---|
| time `t` | seconds | container presentation timestamp of the decoded frame (`video.frame_times_s[frame]`); verified equal to `frame / fps` to the millisecond for Villahermosa |
| image / reference coordinates | px | origin top-left, y down |
| road-plane coordinates `x`, `y` | **nu** (normalized unit) | **not metric**; y down (screen convention); 1 nu = the distance between the two calibration reference points (see `coordinate_systems.road_plane.definition`) |
| angles | degrees | |

No field contains metres, km/h, PET, TTC or any safety score.

## Top-level fields

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | string | `"0.1.0"` |
| `generated_at`, `generator` | string | provenance |
| `source` | object | title, author, licence, URL, attribution line; `source_type` = observed footage |
| `video` | object | file name, width, height, fps, frame_count, duration_s, `frame_times_s[]` |
| `coordinate_systems` | object | definitions of `image`, `reference`, `road_plane` |
| `registration` | object | method, summary, `frames[]` |
| `calibration` | object | `H_cal`, `H_cal_inv`, validation, ROI/exclusions in px and nu, `view_bounds_nu` |
| `tracks[]` | array | cleaned trajectory **segments** |
| `events[]` | array | empty in Phase 1; crossing events are added in Phase 2 |
| `pipeline` | object | detection/tracking/trajectory parameters and summary counts |

### Coordinate chain

```
p_ref   ~ H_reg[t] · p_image(t)        (registration: frame t -> reference frame)
p_plane ~ H_cal    · p_ref             (calibration: reference frame -> road plane)
p_plane ~ H_cal · H_reg[t] · p_image(t)   (apply H_reg[t] first)
```

Matrices are stored row-major as 9 numbers, normalized so the last entry is 1. To draw a
plane point over video frame t: `p_image ~ inv(H_reg[t]) · H_cal_inv · p_plane`.

### `registration.frames[i]`

`{frame, status, reason, H_reg, n_inliers, inlier_ratio, residual_px_median}`.
`status` is `"reference"` (frame 0, identity), `"ok"`, or `"failed"`. **When `status` is
`"failed"`, `H_reg` is `null`** — never an identity matrix. The frontend must not overlay
plane data on that frame's video and should show "registration unavailable".

### `tracks[j]` (one cleaned segment)

| Field | Meaning |
|---|---|
| `track_id` | anonymous tracker ID (an ID is not a verified distinct vehicle) |
| `segment_id` | `"<track_id>.<n>"`; a track is split at long gaps (> 5 frames), failed registration frames, and exits from the analysis region |
| `category`, `class_majority`, `class_counts` | COCO class votes over observed samples |
| `samples.frame[]`, `samples.t[]` | one entry per frame from `t_start` to `t_end`, no gaps |
| `samples.x[]`, `samples.y[]` | road-plane position, Savitzky–Golay smoothed (window 7, quadratic) |
| `samples.interpolated[]` | `true` for linearly interpolated frames (gap ≤ 5 frames); render distinctly |
| `samples.conf[]` | detector confidence; `null` on interpolated samples |
| `t_start`, `t_end` | segment span. **Draw a segment only for `t_start ≤ t ≤ t_end`** — no positions before start or after end |
| `quality` | n_samples, n_observed, n_interpolated, duration_s, mean_conf, net_displacement_nu, moving, smoothing_max_shift_nu, class_flips |
| `review` | `{status, notes}`; status ∈ `verified_continuous`, `uncertain_late`, `unreviewed` (manual review in `configs/<scene>_review.json`) |

Lookup at time t: binary-search `samples.t`, then linearly interpolate between neighbours
(samples are one frame apart, so this never bridges a gap the pipeline did not already bridge).

### `calibration`

`status` = `"approximate_normalized_not_metric"`; `assumption` states the camera model
(level horizon, assumed focal length). `validation` holds the independent parallel-line test.
`exclusion_polygons_nu` mark below-grade roadways that are not on the road plane.

## Files that are not part of the contract

`raw_tracking.json`, `registration.json`, `calibration.json`, `trajectories_raw.json`,
`trajectories_clean.json`, `trajectories_report.json` are pipeline intermediates (kept for
audit and debugging, excluded from Git with `outputs/`).
