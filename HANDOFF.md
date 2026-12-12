# HANDOFF — Intersection Intelligence

Project continuity document. Read this first when resuming work, then `PROJECT_BRIEF.md`.

## Status (2026-12-11, final): v1.0.0 committed locally; publication pending

- Committed so far: Phase 1 `eb41f7b`, Phase 2 `d269860` (local only, no remote).
- Release commit "Release Intersection Intelligence v1.0.0": the Taiwan flagship perception experience (default page), the Villahermosa
  Timing lab (`#/timing-lab`), the config-driven export fix and its tests, README, LICENSE and docs. Nothing is pushed or deployed.
- The flagship visual direction is approved (2026-12-11). Scope is frozen: no more footage, models, features or design iterations.
- Tests: pytest 63 passed; Vitest 13 passed; `tsc` clean; clean `npm run build` verified in a browser (both routes,
  no failed requests or console errors).
- Review media (git-ignored): `outputs/taiwan/final_review/` (screenshots of each mode, `taiwan_perception_demo.mp4`).
  README screenshots (tracked, 1280×720 JPEG): `docs/media/`.

### Release status / open decisions (user)
1. `LICENSE`: official GNU AGPL-3.0 text (byte-identical to gnu.org/licenses/agpl-3.0.txt) covers the **code only**.
   Third-party footage and derived media keep their own licences (README, `data/DATA_SOURCES.md`).
2. v1.0.0 is committed locally (own Git author, no AI attribution). There is **no remote**: creating one, pushing and
   deploying each need separate approval.
3. **Outstanding: public hosting of the Taiwan footage.** A deployed demo would serve the Pexels MP4 (and the README shows a
   frame from it). The Pexels License forbids redistributing the footage as stand-alone media, and re-encoding, trimming
   or downscaling it does **not** by itself resolve that question. Decision pending: it needs the user's judgement, and
   optionally a reading of the Pexels terms or a request to the creator, before any public deployment. Villahermosa
   (CC BY-SA 4.0) is fine with attribution, and derived media must stay CC BY-SA.
4. V1 scope is frozen. Automatic mapping, trajectory forecasting, responsive simulations and multi-camera work belong to
   future versions.

### Static deployment plan (free, no backend)
- The site is `frontend/dist/` (~29 MB: two videos of 10.8 MB and 12.6 MB, plus JSON). `vite.config.ts` uses `base: "./"`,
  so it works from any sub-path.
- Demo assets are git-ignored and need the pipeline plus the raw footage, so a CI build cannot produce them.
  **Deploy the locally built `dist/`:**
  - Option A (simplest): Cloudflare Pages or Netlify, "direct upload": drag and drop `frontend/dist/` in the dashboard.
    No account-side build step.
  - Option B: GitHub Pages from a `gh-pages` branch that contains only the contents of `dist/`. The files are well under
    GitHub's 100 MB per-file limit.
- Rebuild steps: README "Run it", steps 3–5, then `npm run build`. Routing is hash-based (`#/timing-lab`), so no
  server rewrite rules are needed.

## Scope (authoritative: `PROJECT_BRIEF.md`)

**Reconstruct. Replay. Rewrite.** Reconstruct road-user trajectories from intersection
footage → replay video alongside a synchronized bird's-eye view → find where trajectories
cross and compute observed point-arrival time gaps → interactive what-if timing simulation
(relative speed, entry delay) in a React + TypeScript dashboard.

> Correction: Phase 0 assumed a turning-movement counting CLI. That was wrong — counts,
> CSV reports and heatmaps are optional extensions only. The dashboard is required.

Terminology rules: "crossing event / crossing candidate / point-arrival time gap". Never
"near miss", PET, TTC, collision probability or safety score. No metres/km/h without
verified metric calibration. Unique track IDs are not vehicle counts.

## Environment (verified)

- Windows 11, PowerShell; Python 3.11.5 in `.venv` (project-local). CPU only (i7-1355U, 10 cores).
- torch 2.15.0+cpu, ultralytics 8.4.233, opencv-python 5.1.0, numpy 2.4.6, shapely 2.2.0, pytest 9.2.0.
- `lap 0.5.14` (BSD-2) installed explicitly into `.venv` in Phase 0 (ByteTrack dependency). `pip check` clean.
- Node 24.5.0 / npm 11.5.1 available (frontend not started).
- Git: initialised locally with `git init -b main` (Phase 0B). **No commits, no remote.**
  Global author config untouched; no local identity set.
- `../SignalTrace` is a separate project — do not modify.

## Files

| Path | What | In Git? |
|---|---|---|
| `PROJECT_BRIEF.md` | Authoritative scope | yes |
| `HANDOFF.md`, `docs/LEARNING.md` | Continuity + learning guide | yes |
| `data/DATA_SOURCES.md` | Footage provenance, licences, publication rights | yes |
| `test_yolo.py` | Original single-image smoke test | yes |
| `experiments/phase0_track_benchmark.py` | Phase 0 YOLO11n+ByteTrack benchmark | yes |
| `experiments/phase0b_track_registered.py` | Tracking + per-frame registration to frame 0 (drifting camera) | yes |
| `experiments/phase0b_crossing_feasibility.py` | Image-space crossing-candidate search + evidence rendering | yes |
| `yolo11n.pt` | Pretrained COCO weights (AGPL-3.0), reused | no |
| `data/raw/villahermosa_1080p.webm` | **Proposed primary footage** | no |
| `data/raw/gaithersburg_1080p.webm` | Approved development fixture / fallback | no |
| `data/raw/{montreal_1080p.webm,chiangmai.ogv}`, `data/raw/pexels/*` | Rejected candidates (local only; deletable) | no |
| `runs/phase0/`, `runs/phase0b/` | Experiment outputs (summaries, tracks, evidence images) | no |
| `requirements.txt` | Pinned versions (install into `.venv` only) | yes |
| `configs/villahermosa.json` | Scene config: detection, tracking, registration (landmarks), calibration (lines, points, ROI, exclusions), trajectories | yes |
| `configs/villahermosa_review.json` | Manual identity-review verdicts (16 tracks) | yes |
| `src/config.py` | Config loading, JSON helpers | yes |
| `src/detection.py`, `src/tracking.py` | YOLO11n wrapper; detection + ByteTrack loop with timestamps | yes |
| `src/geometry.py` | Homogeneous maths, normalized DLT, degeneracy checks | yes |
| `src/registration.py` | Per-frame ORB+RANSAC registration to frame 0, gates, landmark validation | yes |
| `src/calibration.py` | Vanishing-point calibration, validation, contact points, Region | yes |
| `src/trajectories.py` | Raw observations → validated, segmented, interpolated, smoothed segments | yes |
| `src/export.py` | `scene.json` (schema 0.2.0, contract in `docs/DATA_CONTRACT.md`) | yes |
| `src/process_video.py` | Pipeline CLI (stages: track, register, calibrate, trajectories, crossings, export) | yes |
| `src/crossings.py` | Exact piece-wise path intersection, arrival times, angles, dedup, filters | yes |
| `src/simulation.py` | What-if timing model (reference implementation for the dashboard) | yes |
| `frontend/` | React 19 + TS + Vite dashboard (`src/App.tsx`, `src/sim.ts`, components: VideoPanel, BirdsEye, Timeline, EventPicker, ScenarioPanel) | yes |
| `frontend/public/demo/*` | Demo assets from `scripts/prepare_demo_assets.py` (~18 MB, CC BY-SA derived) | no |
| `scripts/prepare_demo_assets.py` | Builds the dashboard assets from `outputs/` (no inference) | yes |
| `tests/fixtures/villahermosa_focus_segments.json` | 4 reviewed segments for regression (CC BY-SA derived, attributed) | yes |
| `scripts/calibrate.py` | Point picker (`pick`) and calibration render/validation (`verify`) | yes |
| `scripts/review_tracks.py` | Annotated clips, filmstrips, bird's-eye, registration overlays | yes |
| `experiments/phase1_*.py` | Tracker tuning, tuning analysis, road-plane crossing feasibility | yes |
| `tests/` | 59 unit tests (registration, calibration/geometry, tracking config, trajectories, crossings, simulation) | yes |
| `outputs/villahermosa/` | Pipeline outputs, `scene.json`, `review/` evidence | no |

## Phase 0B findings (summary — details in docs/LEARNING.md §0B)

1. **Gaithersburg shows no reliable crossing event.** In the reliable near/mid-field ROI
   (y ≥ 610 px), 36 tracks pass filters and 0 path intersections have a crossing angle ≥ 30°;
   all intersections are same-lane followers. Angled crossings appear only in the far band
   (y 565–610 px) and the reviewed ones were start/end jitter artefacts. Low camera ⇒ the
   junction's conflict area falls in the unreliable band.
2. **Pexels candidates rejected**: 3121459 is a continuous drone descent (scale ×2.9);
   40610787 is near-stationary but pretrained COCO detects ~¼ of top-down cars (0 boxes at
   640); 36304379 has almost no traffic. Pexels terms also forbid "Standalone" distribution
   of the unmodified clip.
3. **Datasets rejected** (inD: trajectories only, no redistribution, non-commercial;
   AI City: password-gated, no publication terms; Waterloo: no licence stated).
4. **Villahermosa (Wikimedia Commons, CC BY-SA 4.0) is the best candidate**: elevated drone
   view of a real junction with conflicting flows. Hovering drift (≤ 82 px, scale ≤ 1.07) is
   removed by per-frame ORB+RANSAC registration (median residual 1.7 px, max 2.3 px).
   YOLO11n @ 1280 + ByteTrack: 205 tracks ≥ 2 s; **2 manually reviewed plausible crossing
   events** (tracks 12×2108, gap 2.53 s, 66°; tracks 12×861, gap 5.45 s, 80°).
   Weakness: only 3 of 130 path intersections pass the angle filter — tracks fragment in the
   congested conflict zone (622 IDs).
5. **Metric calibration not reliably possible** for either clip (no surveyed reference
   distances; Villahermosa also has a below-grade underpass = second plane). Use normalized
   road-plane coordinates.

## Phase 1 results (details: docs/LEARNING.md §1)

- Tracker: detector conf 0.10 (was 0.25, which disabled ByteTrack's low-score stage), buffer 60.
  The anchor vehicles 12, 586, 66 and 64 each keep a single ID. Visually verified (§1.8).
- Registration: 671/828 frames ok. 157 fail from ~21.5 s (drone zoom) and are recorded as failed,
  not as identity. Landmarks on ok frames: p50 1.4 px, p95 4.0 px.
- Calibration: vanishing point + level horizon + f = 1070 px (assumed) + 2-point similarity → normalized
  units. Independent lines are parallel within 2.9°. NOT metric.
- Trajectories: 282 segments (173 moving), split at gaps > 5 frames, failed registration and region exits.
- Candidate events in the road plane (Phase 2 will finalize): 12×586 2.49 s / 48.9°, 12×66 5.52 s /
  55.3°, 12×64 4.19 s / 41.9°. Stable across contact point, focal length and smoothing.

## Phase 2 results (details: docs/LEARNING.md §2)

- 23 crossing events (angle ≥ 30°). E001–E003 are reviewed on video and identity-verified:
  12×66 5.52 s / 55.3°, 12×586 2.49 s / 48.9°, 12×64 4.19 s / 41.9°. E004 (12×244) has identity verified only.
- Simulation: `t_new = t_start + (t − t_start)/k + d`; fixed paths, no reactions; observed data immutable.
- `scene.json` schema 0.2.0 includes events, crossing params and the simulation model with assumptions.

## Phase 3 results (details: docs/LEARNING.md §3)

- The dashboard runs at http://localhost:5173/ and defaults to E002 (12×586, observed gap 2.49 s).
- Verified in headless Chrome at 1920×1080:
  - playback with synced boxes;
  - bird's-eye positions;
  - event switching;
  - what-if sliders (matching Python);
  - reset;
  - failed-registration banners;
  - production build via `vite preview`;
  - no console errors.
- Screenshots: `outputs/villahermosa/dashboard_screenshots/` (first version) and `.../redesign/` (current).
- Redesign: story layout (headline → 01 Reconstruct → 02 Understand → 03 Rewrite), plain-language labels, fits 1920×1080 exactly.
- Perception view (LEARNING §3.5): the photograph was replaced by a data-only computed scene (corridors, arrowheads, trails, ghost, arrival countdowns). `birdseye.jpg` is no longer loaded. Screenshots and `perception_demo.mp4` are in `outputs/villahermosa/dashboard_screenshots/perception/`.

## Final visual pass: Taiwan flagship (awaiting visual review, NOT committed)

- Flagship page (default route): `frontend/src/perception/` shows the Taiwan perception experience with three synchronized modes
  (original footage, AI detection & tracking, perception scene). The Villahermosa dashboard is unchanged at `#/timing-lab`.
- Assets: `.venv/Scripts/python.exe scripts/prepare_demo_assets.py configs/taiwan.json taiwan` writes to
  `frontend/public/demo/taiwan/` (git-ignored, including the raw MP4). The hand-traced map source is `configs/taiwan_map.json` (tracked).
- Taiwan: 0 crossing events, so no timing scenario is shown. Wrocław 28–42 s was validated: 0 events (best 28.7°, a follower, not a crossing).
- Export: calibration uncertainty is config-driven; unknown values are null (`tests/test_export.py`).
- Review media: `outputs/taiwan/final_review/` (screenshots of each mode plus `taiwan_perception_demo.mp4`).
- Details: docs/LEARNING.md §3.7.

## Commands

```
.venv/Scripts/python.exe -m src.process_video configs/villahermosa.json --stages all      # ~5 min CPU
.venv/Scripts/python.exe -m src.process_video configs/villahermosa.json --stages calibrate,trajectories,crossings,export   # ~35 s, no video work
.venv/Scripts/python.exe experiments/phase1_crossing_check.py
.venv/Scripts/python.exe scripts/review_tracks.py configs/villahermosa.json
.venv/Scripts/python.exe scripts/calibrate.py verify configs/villahermosa.json
.venv/Scripts/python.exe -m pytest tests -q
```
Dashboard:
```
.venv/Scripts/python.exe scripts/prepare_demo_assets.py configs/villahermosa.json   # once; writes frontend/public/demo/
cd frontend && npm install && npm run dev          # http://localhost:5173/
npm test                                           # Vitest parity checks
npm run build && npm run preview                   # static production build in frontend/dist/
```
Use `PYTHONIOENCODING=utf8` in Git Bash if the console raises a cp1252 encoding error.

## Timing (CPU i7-1355U, Villahermosa 1080p, 829 frames)

| Stage | Measured |
|---|---|
| detection (YOLO11n @1280) | p50 189 ms/frame, p95 244 |
| tracking (ByteTrack) | p50 18 ms/frame |
| registration | p50 65 ms/frame (~67 s total) |
| calibrate / trajectories / crossings / export | 1 s / 26 s / 7 s / 1 s |

## Open items for Phase 2+

- Phase 4: README, LICENSE (AGPL-3.0 proposed) + media attribution, decide how demo assets ship with a
  static deploy (they are git-ignored now), record the 30–45 s demo.
- Optional: keyframe re-anchoring to recover the zoomed tail; vectorize trajectory projection.
- Licensing: code AGPL-3.0 (proposed); derived Villahermosa media CC BY-SA 4.0 with attribution
  (see `data/DATA_SOURCES.md`).
