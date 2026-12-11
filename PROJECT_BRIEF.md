# Intersection Intelligence — Authoritative Project Brief

> Received 2026-12-11. This document is the authoritative project scope. It supersedes the
> scope assumptions made during Phase 0 (which proposed a turning-movement counting CLI).
> Section 3 records the Phase 0 review decisions.

## 1. Project objective

Build Intersection Intelligence, a visually compelling computer vision and traffic trajectory intelligence prototype.

The project is intended to demonstrate applied AI, computer vision, computational geometry, software engineering, simulation, frontend development and technical product thinking.

The primary audience is technical recruiters, engineering leaders, startup founders and potential employers.

The goal is a working, defensible weekend project with a compelling 30–45 second LinkedIn demonstration and a reproducible GitHub repository.

The core concept is:

**Reconstruct. Replay. Rewrite.**

- Reconstruct road-user trajectories from ordinary intersection footage.
- Replay the original footage alongside a synchronized bird's-eye representation.
- Identify where road-user trajectories cross and calculate their observed arrival-time gaps.
- Explore what-if scenarios by changing a selected road user's relative speed or entry timing.

This is not primarily a traffic-counting application.

Turning movement counts, CSV reports and heatmaps are optional extensions, not the main deliverable.

## 2. Required MVP

1. One suitable stationary intersection video, ideally 20–40 seconds.
2. Pretrained YOLO11n object detection.
3. ByteTrack multi-object tracking.
4. Road-user trajectories with timestamps.
5. Camera-to-road-plane homography.
6. Trajectory filtering and quality checks.
7. Geometric identification of crossing trajectories.
8. Interpolated timestamps at shared crossing points.
9. Observed point-arrival time gaps.
10. A simple counterfactual timestamp simulation engine.
11. A React and TypeScript interactive dashboard.
12. Synchronized original video and bird's-eye trajectory replay.
13. Selectable crossing events.
14. Relative-speed and entry-delay controls.
15. Observed versus simulated arrival-gap comparison.
16. Mathematical unit tests, documented limitations and a reproducible processing pipeline.

The dashboard is a required deliverable, not a stretch goal.

## 3. Phase 0 review and decisions

Approved:

- Existing Python 3.11 virtual environment.
- CPU-only PyTorch.
- YOLO11n at imgsz=640 as the initial configuration.
- ByteTrack and the explicitly installed lap dependency.
- Preservation of Phase 0 experiment scripts and results.
- Existing Git exclusions, subject to further review.
- Gaithersburg footage as a development fixture.
- Restricting analysis to a reliable region of interest when necessary.
- Local Git initialization using `git init -b main`.

Not yet approved:

- Gaithersburg as the final demonstration footage.
- Turning movement counts as the core product.
- Making the dashboard optional.
- Unverified conversion to metres or km/h.
- Automatic joining of fragmented tracks without validation.
- Public repository creation, remote configuration, pushing or publishing.
- Final repository licensing without confirming the applicable requirements.

Do not discard existing experiments or documentation.

## 4. Footage selection follow-up

The Gaithersburg clip is stable but has a low camera angle, significant occlusion and substantial track fragmentation. Its suitability for crossing trajectory analysis has not yet been demonstrated.

Spend no more than 30 minutes investigating better footage. Prioritize:

- Stationary elevated, rooftop or overhead intersection footage.
- Clear vehicle visibility.
- Multiple crossing trajectories.
- Minimal camera movement.
- Minimal occlusion.
- Visible road markings.
- Approximately 20–40 seconds of useful footage.
- Clear usage and publication rights.

Previously identified candidate sources (candidates, not verified approvals):

- https://www.pexels.com/video/traffic-on-an-intersection-road-in-a-city-3121459/
- https://www.pexels.com/video/busy-urban-intersection-from-above-36304379/
- https://www.pexels.com/video/aerial-view-of-busy-urban-traffic-intersection-40610787/
- https://uwaterloo.ca/waterloo-intelligent-systems-engineering-lab/datasets/waterloo-multi-agent-traffic-dataset-intersection
- https://levelxdata.com/ind-dataset/
- https://www.aicitychallenge.org/2020-data-and-evaluation/
- Appropriately licensed Wikimedia Commons footage.

Distinguish permission to process footage locally from permission to publish raw footage, annotated footage, screenshots and derived demo assets.

If no better suitable footage is found within the time limit, use the Gaithersburg development footage and restrict analysis to a reliable region.

Run a short tracking experiment on any promising replacement before committing to it. Show evidence of at least one plausible pair of crossing trajectories. Do not assume that a stable camera automatically means the footage supports the intended analysis.

If real footage does not provide a sufficiently reliable crossing event, use clearly labelled synthetic trajectories for the simulation demonstration while retaining the real footage perception demonstration.

Never fabricate a real traffic event.

## 5. Technical architecture

### Offline Python processing pipeline

Video input → object detection → object tracking → trajectory extraction → calibration → trajectory filtering → crossing analysis → structured JSON export.

Python 3.11, PyTorch CPU, Ultralytics YOLO11n, ByteTrack, OpenCV, NumPy, Shapely, pytest.

### Static frontend

React, TypeScript, Vite, Canvas or SVG, CSS.

The frontend loads precomputed trajectory and event data and synchronizes it with video playback. No backend server, database, authentication, cloud inference or real-time neural network processing. The browser performs the lightweight what-if timestamp calculations locally. Avoid unnecessary frameworks and abstractions.

## 6. Detection and tracking

- Start with YOLO11n at 640, CPU inference.
- Preserve original frame timestamps; process every frame initially (temporal accuracy matters; offline is fine). No real-time optimization without demonstrated need.
- Consider cars, trucks, buses, motorcycles, bicycles and pedestrians where detection quality supports them.
- Keep original detected classes in raw data. A normalized vehicle category may be used for analysis, but do not discard original class information.
- Merging class labels after tracking does not repair fragmented identities.
- Track quality matters more than track count.
- Filter short, unreliable or clipped trajectories. Use a documented region of interest.
- Avoid aggressive interpolation across long occlusions and unverified identity stitching.
- Retain raw and cleaned trajectory information separately.
- Evaluate selected trajectories with visual inspection and a small manually reviewed sample.
- Do not report unique track IDs as verified distinct vehicle counts.

## 7. Calibration and trajectory reconstruction

- Manually configured planar homography from image ↔ road-plane point correspondences.
- Explain the transformation, homogeneous coordinates and assumptions.
- Choose an appropriate road-contact point for the camera angle (bottom-centre for angled footage; centre may suit overhead footage).
- Use normalized road-plane coordinates unless reliable real-world calibration measurements are available.
- Do not report metres, km/h or physically accurate speeds without verified metric calibration.
- Preserve timestamps, track IDs, coordinates, confidence and source metadata.

## 8. Crossing trajectory analysis

Use geometric line-segment intersections (or Shapely) to identify shared trajectory points. For each valid crossing:

- Identify the participating track IDs.
- Determine the spatial crossing point.
- Interpolate the timestamp at which each track reached that point.
- Calculate the absolute difference: `gap = abs(t_A - t_B)`.
- Record event quality and review status.

Handle parallel paths, overlapping segments, duplicate intersections, missing samples, invalid timestamps and fragmented tracks.

Terminology: crossing event, crossing candidate, point-arrival time gap. Do not label every intersection a near miss. Do not claim validated post-encroachment time, time-to-collision, collision probability or a safety score.

## 9. Counterfactual simulation

Keep the observed spatial trajectory fixed. For a selected track:

```
t_new = t_start + (t_original - t_start) / speed_multiplier + entry_delay
```

- `t_start`: the track's reference start time; `speed_multiplier` > 0; `entry_delay` in seconds.
- Recalculate the selected track's arrival time at the crossing point and compare simulated vs observed gap.
- Observations are immutable; observed and simulated data are clearly distinguished.
- This is a fixed-path timestamp simulation, not a physical traffic simulator (no acceleration limits, braking, reactions or vehicle interactions).
- Do not claim a larger gap proves improved safety.
- Test with deterministic synthetic examples.

## 10. Frontend and demo design

Polished dark traffic-intelligence dashboard. Design tokens: background `#0B1018`, panels `#151E2B`, primary `#38BDF8`, secondary `#FBBF24`, crossing highlight `#F87171`, comparison `#4ADE80`.

Required layout: original video; synchronized bird's-eye trajectory view; playback controls and timeline; crossing-event markers; selectable event inspector; observed arrival-gap metric; simulated arrival-gap metric; relative-speed slider; entry-delay slider; reset scenario control; clear observed/simulated labels; data source attribution and limitations.

Anonymous track IDs. No facial recognition or licence plate identification. No fabricated metrics.

The demo should show the progression: raw footage → tracked movement → reconstructed trajectories → crossing analysis → interactive simulation.

## 11. Repository structure (guide, not a mandate for empty files)

```
intersection-intelligence/
    README.md  PROJECT_BRIEF.md  HANDOFF.md  LICENSE  THIRD_PARTY_NOTICES.md
    .gitignore  requirements.txt
    configs/intersection.json
    data/DATA_SOURCES.md  data/raw/
    models/
    experiments/phase0_track_benchmark.py
    src/  __init__.py process_video.py detection.py tracking.py calibration.py
          trajectories.py conflicts.py simulation.py export.py
    scripts/calibrate.py  scripts/generate_synthetic.py
    tests/test_calibration.py test_trajectories.py test_conflicts.py test_simulation.py
    outputs/
    frontend/ package.json public/demo/ src/{App.tsx,main.tsx,types.ts,styles.css,components/,lib/}
    docs/LEARNING.md ARCHITECTURE.md EVALUATION.md LIMITATIONS.md
```

## 12. Data contract

Versioned JSON schema containing: source type (observed | synthetic); source attribution; video metadata; duration and frame rate; coordinate system; calibration status; track IDs and classes; timestamped trajectory samples; crossing event IDs; participating track IDs; crossing coordinates; arrival timestamps; arrival gaps; review status and quality information. Consistent units across Python and TypeScript.

## 13. Testing and evaluation

Test: homography against known points; invalid/degenerate calibration; trajectory filtering; timestamp interpolation; crossing vs non-crossing paths; duplicate events; missing/invalid samples; arrival gaps; speed-multiplier and entry-delay transforms; immutability of observed data; Python/TypeScript agreement; video/trajectory synchronization.

Record actual performance measurements and manually reviewed examples. Do not invent accuracy/precision/recall/tracking metrics without ground truth. Keep diagnostic proxies distinct from validated metrics.

## 14. Git and licensing

- Local git init approved. No commit, remote, push or publish without approval. Preserve existing Git author configuration.
- Exclude: .venv, node_modules, caches, downloaded model weights, raw footage, temporary sample images, generated experiment outputs, secrets, unnecessary large files.
- Review exact Ultralytics code and model licensing. AGPL-3.0 is the proposed repository licence, subject to confirmation.
- Maintain third-party notices and footage attribution.
- Excluding weights from Git does not by itself eliminate licensing obligations.
- Do not modify SignalTrace.

## 15. Technical learning requirements

Before each phase explain what is being built and why: inputs/outputs, data flow, important functions/algorithms, mathematical foundations, design decisions, alternatives/trade-offs, complexity, error causes and resolutions, testing strategy, limitations. Distinguish pretrained, third-party library and own contributions. Keep docs/LEARNING.md and HANDOFF.md current. Include knowledge checks and interview questions. Use exact filenames, paths and reproducible commands.

## 16. Implementation phases

- Phase 0B: Scope correction and final footage feasibility.
- Phase 1: Detection, tracking, calibration and trajectory extraction.
- Phase 2: Crossing analysis, simulation engine and structured export.
- Phase 3: Interactive React dashboard and synchronized replay.
- Phase 4: Evaluation, testing, documentation, demo polish and publication preparation.

Target ~16–20 active development hours. Prioritize the required MVP; cut optional features before cutting the simulation or dashboard.

## 17. Phase 0B instructions

1. Save this brief.
2. Correct existing project scope assumptions.
3. Initialize Git locally and verify exclusions.
4. Investigate alternative footage within the strict time limit.
5. Evaluate the selected footage for actual crossing trajectory feasibility.
6. Confirm whether reliable metric calibration is possible; otherwise use normalized coordinates.
7. Propose the revised Phase 1 plan.
8. Report findings, files changed, commands, evidence, limitations and remaining blockers.

Stop and wait for approval. Do not build turning-movement analytics or an elaborate CLI reporting system.
