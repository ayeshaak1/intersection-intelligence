# LEARNING — Intersection Intelligence technical guide

Cumulative guide. Each phase adds a section. Labels used throughout:

- **[Pretrained]** capability that comes from model weights we did not train.
- **[Library]** functionality provided by a third-party library.
- **[Ours]** engineering we designed and wrote.

---

## Phase 0 — Feasibility

### 0.1 Purpose

Answer "can this work, on this hardware, with this footage?" before writing an
application. Phase 0 is meant to surface failure modes cheaply: unusable footage, an
unworkable frame rate, or tracks too fragmented to describe crossings.

### 0.2 Pipeline as tested

```
video file ──► OpenCV decode (BGR frame, 1920x1080)
          ──► YOLO11n detector  [Pretrained + Library]   boxes, class, confidence
          ──► ByteTrack         [Library]                boxes + persistent track IDs
          ──► bottom-centre point per box, per frame  [Ours]
          ──► track-quality proxies + trajectory overlay [Ours]
```

Script: `experiments/phase0_track_benchmark.py`.

### 0.3 Object detection (YOLO11n) [Pretrained + Library]

- **Input:** one image, letterboxed to `imgsz` (640 → 640x384 for 16:9, keeping the aspect ratio and padding to a multiple of 32).
- **Output:** N boxes `(x1, y1, x2, y2)`, class id (80 COCO classes), confidence.
- **Internals (conceptual):** a convolutional backbone extracts features at 3 scales,
  and a neck fuses them. An anchor-free head predicts a box and class scores at each
  grid cell. Non-maximum suppression (NMS) then removes overlapping duplicates.
- **Why `imgsz` matters:** a car 40 px tall at 1080p becomes ~14 px at 640 input. That
  is below the size at which the smallest feature map (stride 32) resolves objects
  well, so far-away vehicles are missed or flicker.
- **Measured tradeoff:** 960 gave +20% detections per frame for 1.6x the latency, but
  no extra useful trajectories (89 vs 90 tracks moving >200 px). The extra detections
  were far-field vehicles that track poorly anyway.
- **Limitation:** COCO "truck" includes pickups, so pickups flip between car and truck
  from frame to frame. Fix: merge into a "vehicle" category and keep a majority vote per track.

### 0.4 Multi-object tracking (ByteTrack) [Library]

Tracking assigns each detection to an existing track ("tracking-by-detection").

1. **Motion prediction:** each track holds a Kalman filter with a constant-velocity
   model over the box state (centre x, centre y, aspect ratio, height, and their
   velocities). It predicts where every track should appear in the new frame.
2. **Cost matrix:** `cost[i, j] = 1 − IoU(predicted_box_i, detection_j)`, optionally fused with detection score.
3. **Assignment:** solve the linear assignment problem (minimise total cost, one-to-one).
   The `lap` package implements the Jonker-Volgenant algorithm, which is O(n³) worst
   case. That is trivial here, with n ≈ 10–20 objects.
4. **ByteTrack's key idea, a two-stage match:** first match the high-confidence
   detections (≥ 0.25). Then try to match the remaining tracks to *low*-confidence
   detections (0.1–0.25). Partially occluded objects often score low, and this keeps
   their IDs alive instead of discarding them.
5. **Lifecycle:** unmatched high-score detections start new tracks. Unmatched tracks are
   kept "lost" for `track_buffer` = 30 frames (1 s), then removed.

**Why not BoT-SORT (the Ultralytics default)?** It adds global motion compensation
(GMC) for moving cameras, and optionally appearance ReID. Our camera is static, so
GMC costs time for no benefit.

**Failure modes observed:**
- Occlusion by a large near vehicle lasting longer than the Kalman prediction stays valid produces a new ID.
- Boxes clipped at the frame edge make the box centre jump.
- Tiny, overlapping far-field boxes give unreliable IoU, so IDs swap.

### 0.5 Camera-stability probe [Ours, using OpenCV]

Homography-based ground mapping and fixed counting zones both assume the camera does
not move. We measured that assumption instead of trusting it:

1. Detect ORB keypoints (fast binary corner descriptors) in frame 0 and in one frame per second.
2. Match descriptors with Hamming distance (cross-checked).
3. Fit a homography with RANSAC, so that moving cars become outliers and the static background forms the inliers.
4. Report the median displacement of the inlier points.

| Clip | Mean / max background shift | Verdict |
|---|---|---|
| Gaithersburg | 0.02 / 1.0 px | Stationary ✔ |
| Chiang Mai | 25 / 38 px | Handheld drift ✘ |
| Montreal | 73 / 443 px | Panning ✘ |

### 0.6 Homography (preview for Phase 1)

A planar homography H (a 3x3 matrix with 8 degrees of freedom) maps image pixels to
road-plane coordinates in metres:

```
[X, Y, W]ᵀ = H · [u, v, 1]ᵀ ,   ground point = (X/W, Y/W)
```

- It needs ≥ 4 point correspondences, no three of them collinear; `cv2.findHomography`
  solves this with DLT (least squares) and optional RANSAC.
- **We map the bottom-centre of each box**, because that is where the vehicle touches
  the road plane. The box centre is above the road, so mapping it would be biased.
- **Limitation, specific to this footage:** the camera is low, at pedestrian height. At
  grazing angles a 1 px error in the far band covers metres of ground. Ground-plane
  positions and speeds are trustworthy only in the near/mid field.
- Reference points could be lane-line ends and crosswalk corners, measured from public
  aerial imagery or OSM, or derived from standard US lane width (~3.66 m).

### 0.7 Measuring performance correctly

- **Warm-up:** discard the first frames. The first calls pay for memory allocation and kernel selection.
- **Report p50 and p95, not just the mean.** Laptop CPUs throttle, and the tail affects real-time behaviour.
- **Separate model time from pipeline time.** "Wall" time includes the tracker and Python overhead.
- The earlier single-image test (84.9 ms) included warm-up, so it is not comparable to
  the steady-state 52.9 ms p50.

### 0.8 Ground-truth-free quality proxies [Ours]

Without labelled data we cannot compute MOTA or IDF1, so we used proxies:

| Proxy | Signals |
|---|---|
| Unique IDs vs plausible vehicle count | Fragmentation |
| Tracks shorter than 1 s | Flicker / false positives / ID breaks |
| Tracks born or dying mid-frame (not at edges) | ID switches, since real vehicles enter and leave at edges |
| Class flips within a track | Classifier ambiguity |
| Tracks moving > 200 px | Candidate "meaningful" trajectories |

These proxies indicate where problems are, but they don't measure accuracy. Phase 1
should add a small manually reviewed sample (e.g. 10–20 selected trajectories checked
frame by frame for identity continuity) so that claims about selected trajectories are
backed by evidence.

> Scope note (added in Phase 0B): Phase 0 assumed a turning-movement counting tool. The
> authoritative brief (`PROJECT_BRIEF.md`) makes crossing trajectories, arrival gaps and
> the what-if dashboard the product. Counts are optional extensions.

### 0.9 Licensing notes

- Ultralytics (code and YOLO11 weights): **AGPL-3.0**. Distributing the project, or
  serving it over a network, triggers source-sharing obligations. The simplest
  compliant path for a public portfolio repo is to license it AGPL-3.0, and to download
  the weights rather than commit them.
- Footage: **CC BY 4.0**. Attribution is required and changes must be indicated.
  Derived screenshots and GIFs are fine with attribution. Raw video stays out of Git
  (it's large; fetch it with a script).
- The rejected candidates were CC BY-SA 4.0. That would also be usable, but share-alike
  would apply to derived media.
- torch, OpenCV, numpy, shapely, and lap are permissive (BSD / Apache / MIT).

### Knowledge check (Phase 0)

1. Why map the bottom-centre of a bounding box through the homography rather than its centre?
2. ByteTrack keeps detections with confidence 0.1–0.25 for a second matching stage. What problem does that solve, and what is the risk?
3. Why did going from imgsz 640 to 960 increase detections but not useful trajectories?
4. Why is RANSAC necessary when estimating camera motion in a traffic scene?
5. Why discard warm-up frames when benchmarking?

### Interview questions

- Explain the difference between detection and tracking. Why not just match each box to the nearest box in the previous frame?
- What does a Kalman filter predict, and what are its assumptions in ByteTrack?
- What is the Hungarian / linear assignment problem, and what is its complexity?
- How many point correspondences does a homography need, and why? When is a homography the wrong model?
- How would you evaluate a tracker without ground truth? With ground truth (MOTA, IDF1, HOTA)?
- What are the obligations of using AGPL-3.0 software in a web service?

---

## Phase 0B — Scope correction and final footage feasibility

### 0B.1 Purpose

The product is now defined: **Reconstruct → Replay → Rewrite** (see `PROJECT_BRIEF.md`).
Phase 0B asks a sharper question than Phase 0. A stable camera and good detections are not
enough. The footage must contain **real, reliably tracked pairs of trajectories that cross**,
otherwise there is nothing for the crossing analysis or the simulation to work on.

### 0B.2 How the footage was screened (evidence, not impressions)

| Check | Tool | Rejects |
|---|---|---|
| Licence and publication rights | Official licence pages | inD, AI City, Waterloo; Pexels for raw redistribution |
| Camera motion over time | ORB + RANSAC vs frame 0, every 0.5 s: displacement and scale | Pexels 3121459 (drone descent, scale ×2.9) |
| Detectability | YOLO11n at 640 and 1280 on a mid-clip frame | Pexels 40610787 (top-down: 0 boxes at 640) |
| Crossing feasibility | Tracking → crossing search → manual review | Gaithersburg (no reliable crossing) |

**Why pretrained COCO fails from directly overhead [Pretrained limitation]:** COCO images
are mostly taken at eye level, so the network learned what cars look like from the side and
front. A roof seen from above is out of distribution. Oblique elevated views (Villahermosa)
sit in between and work moderately. Aerial-trained models (e.g. DOTA oriented-box models)
exist, but they would change the model and its licensing, so they were not pursued.

### 0B.3 Frame registration for a hovering drone [Ours, using OpenCV]

The Villahermosa drone drifts up to 82 px and zooms about 7% over 28 s. Trajectories must
live in one fixed coordinate frame, so each frame t is mapped back to frame 0:

```
p_ref ~ H_t · p_t        (homogeneous coordinates, H_t is 3x3, 8 DOF)
```

- **Why a homography is the right model:** the road is (approximately) a plane. Any two
  views of a plane are related exactly by a homography, whatever the camera's motion.
  Buildings and trees break the planar assumption, but they are a minority of matches, and
  RANSAC treats them, along with moving cars, as outliers.
- **Steps:** ORB keypoints at half resolution → Hamming brute-force match to frame 0 →
  `cv2.findHomography(..., RANSAC, 2.0)` → rescale to full resolution:
  `H_full = S⁻¹ · H_half · S`, where `S = diag(0.5, 0.5, 1)`.
- **Quality evidence:** median inlier residual 1.7 px (max 2.3 px); at least 287 inliers in every frame.
- **Design choice:** register against frame 0 directly rather than chaining frame-to-frame
  estimates. Chaining accumulates drift, and direct registration works here because the
  total motion is small.
- **Cost:** brute-force matching is O(n·m) descriptor comparisons (n, m ≈ 4000), about
  390 ms per frame. That's acceptable offline. FLANN/LSH matching, fewer features, or
  registering every k-th frame with interpolation would be faster.
- **Tracking stays in raw image coordinates.** ByteTrack's IoU matching tolerates about
  3 px per 0.5 s of drift. Only the trajectory points are mapped through H_t.
- **Limitation:** the below-grade underpass is a different plane, so points there are mis-registered. Exclude it from the ROI.

### 0B.4 Crossing candidates [Ours, using Shapely]

For each pair of filtered tracks A and B (polylines in a common coordinate frame):

1. `LineString(A).intersection(LineString(B))` returns the empty set, a Point, a MultiPoint, or
   a line (collinear overlap). Pairwise search over N tracks costs O(N²) pairs × O(kA·kB)
   segment tests. A Shapely STRtree spatial index can prune pairs whose bounding boxes don't overlap.
2. **Arrival time by interpolation:** project the crossing point onto each path to get its
   arc length s, then linearly interpolate time against cumulative arc length:
   `t(s) = t_i + (s − s_i)/(s_{i+1} − s_i) · (t_{i+1} − t_i)`.
   This assumes constant speed between two consecutive samples (33 ms apart), which is reasonable.
3. `gap = |t_A − t_B|`.

**What the experiment taught us (real failure modes):**
- **Following vehicles create false crossings.** Two cars in the same lane have nearly
  identical, jittery paths that touch many times (up to 11 intersections per pair).
  Requiring a **crossing angle ≥ 30°**, with heading measured over ±0.5 s, removed all of them.
- **Track start/end jitter creates false angles.** Reject intersections within 0.5 s of either track's first or last sample.
- **Merges are not crossings.** Paths converging at shallow angles have ill-conditioned
  intersection points: a tiny lateral error moves the point a long way along the path.

**Projective invariance (why image-space screening was valid):** a homography maps lines to
lines and preserves incidence. If two paths cross in the image, they cross on the road
plane. Arc-length *ratios* are not preserved, though (only the cross-ratio is), so
interpolated arrival times shift slightly after calibration. Phase 1/2 compute them on the road plane.

### 0B.5 Results

| Footage | Filtered tracks | Path intersections | Angle ≥ 30° | Manually plausible |
|---|---|---|---|---|
| Gaithersburg (ROI y ≥ 610) | 36 | 50 (gap ≤ 10 s) / 219 (≤ 70 s) | 0 | 0 |
| Gaithersburg (no ROI, diagnostic) | 81 | 922 | 32 | 0 of 2 reviewed (jitter artefacts in far band) |
| Villahermosa (registered, 1280) | 94 | 130 (gap ≤ 30 s) | 3 | **2 of 2 reviewed** |

Reviewed Villahermosa events (zoomed frames at t−1, t, t+1 s around each arrival, in
`runs/phase0b/villahermosa_crossings/zoom_*.jpg`):
- Track 12 (car crawling east in the queue, 419 consecutive samples, always "car", mean
  conf 0.53) × track 2108 (car exiting the side street northbound): gap 2.53 s, angle 66°.
- Track 12 × track 861 (an earlier car making the same side-street movement): gap 5.45 s, angle 80°.

These are crossing *candidates with manual review*, not validated safety measurements.

### 0B.6 Metric calibration decision

A metric homography needs ≥ 4 image points with known road-plane coordinates in metres.
Neither clip has surveyed reference distances. Lane widths and aerial-imagery measurements
would be assumptions, not verified calibration. **Decision: normalized road-plane
coordinates** (a unit square or a schematic layout), and speeds expressed as relative
multipliers, never km/h. A metric option could be added later, but only with stated
uncertainty and a clear label.

### Knowledge check (Phase 0B)

1. Why is a homography sufficient to stabilise a drone view of a road, but not of a city skyline?
2. Two cars follow each other in one lane. Why do their paths "intersect", and how did we filter this?
3. Why are intersections at shallow angles numerically ill-conditioned?
4. A homography preserves whether two paths cross. Why might the interpolated arrival time still change after calibration?
5. Why track in raw image coordinates and register only the trajectory points?

### Interview questions

- What is RANSAC? Derive how many iterations you need for a given outlier ratio and confidence.
- Explain homogeneous coordinates and why a homography has 8 degrees of freedom, not 9.
- How would you make the pairwise crossing search scale to 10,000 tracks?
- You found only 3 valid crossings among 130 path intersections. How do you decide whether that is a data problem, a tracking problem, or a filtering problem?
- What is the difference between permission to process data and permission to publish derived media? Give an example from this project.

---

## Phase 1 — Detection, tracking, registration, calibration, trajectories

### 1.1 Purpose and data flow

Phase 1 turns the video into **cleaned road-plane trajectories with timestamps** and a draft
data contract. It deliberately stops before crossing analysis (Phase 2).

```
video ──► detection [Pretrained YOLO11n] ──► tracking [Library ByteTrack] ──► raw_tracking.json
   │                                                     (boxes + anonymous IDs per frame, t_pts)
   └──► registration [Ours, OpenCV ORB/RANSAC] ──► registration.json (H_reg[t] or failure, per frame)
manual lines/points ──► calibration [Ours] ──► calibration.json (H_cal, validation)
raw + H_reg + H_cal ──► trajectories [Ours] ──► trajectories_raw.json  (every observation, flags)
                                            └─► trajectories_clean.json (segments, smoothed, interp flags)
everything ──► export [Ours] ──► scene.json (versioned contract for the dashboard)
```

Run: `.venv/Scripts/python.exe -m src.process_video configs/villahermosa.json --stages all`
(stages: `track,register,calibrate,trajectories,export`; each reads the previous stage's JSON,
so a late stage can be rerun alone).

### 1.2 Who did what

| Part | Pretrained / Library / Ours |
|---|---|
| Recognising cars in pixels | **Pretrained**: YOLO11n COCO weights by Ultralytics. We did not train or fine-tune anything. |
| Linking boxes into tracks | **Library**: ByteTrack as implemented in Ultralytics 8.4.233 (algorithm by Zhang et al., 2022). We call `BYTETracker.update` directly. |
| ORB features, RANSAC homography, matching | **Library**: OpenCV. ORB (Rublee et al.) and RANSAC (Fischler & Bolles) are not ours. |
| Registration design: masking, gates, failure semantics, landmark validation | **Ours** |
| Normalized DLT with degeneracy checks, vanishing-point calibration, validation | **Ours** (standard textbook methods, Hartley & Zisserman, implemented by us) |
| Polygon tests | **Library**: Shapely |
| Trajectory segmentation, interpolation, Savitzky–Golay smoothing, contact-point study | **Ours** |
| Tuning experiment, review tooling, export, tests | **Ours** |

### 1.3 Detection and tracking (`src/detection.py`, `src/tracking.py`)

- Every frame is decoded and processed. `t_pts` = `CAP_PROP_POS_MSEC` after `read()`.
- **Bug found and fixed (root cause):** in Phase 0/0B the detector threshold was `conf=0.25`,
  equal to ByteTrack's high threshold. ByteTrack's key idea is a *second* association
  stage using low-score boxes (0.1–0.25) to keep tracks alive through partial occlusion;
  with the detector discarding everything below 0.25, that stage never received input.
  Fix: detector `conf=0.10` (= `track_low_thresh`), and `run_detection_tracking` refuses
  to run if `conf > track_low_thresh` (`strict=True`).
- **Controlled tuning experiment** (`experiments/phase1_tracker_tuning.py`, then
  `experiments/phase1_tuning_analysis.py`): one variable at a time.

| Variant | conf | buffer | IDs | tracks ≥ 2 s | < 1 s | median len (frames) |
|---|---|---|---|---|---|---|
| A0 (Phase 0B control) | 0.25 | 30 | 666 | 214 | 332 | 30 |
| A1 | 0.10 | 30 | 567 | 272 | 177 | 56 |
| A2 (chosen) | 0.10 | 60 | 539 | 270 | 167 | 60 |

  The decision was based on **identity continuity of anchor vehicles**, not ID totals.
  The vehicle that was Phase 0B ID 2108 took 2 IDs (coverage 0.60) in A0, 2 IDs (0.90) in A1,
  and 1 ID (586) in A2. Phase 0B 861 → one ID (66) in A1/A2. Track 12 and 64 → one ID in all.
  A longer buffer is *not* automatically better: it lets a lost track be re-associated
  after up to 2 s, which can mean bridging to the wrong vehicle. A2 bridged 32 gaps over 30 frames;
  the motion audit found no implausible jumps, and the critical bridge (586, frames 273→317)
  was checked visually (§1.8).
- Note: in this Ultralytics version `max_frames_lost = track_buffer` (not scaled by fps).

### 1.4 Registration (`src/registration.py`)

Drone footage drifts, so every frame t gets its own homography to the reference frame 0.

1. ORB keypoints on a half-resolution grey frame, **with a mask**: every detected road-user
   box (+6 px) is excluded, so features come from static road markings and buildings.
2. Brute-force Hamming matching + Lowe ratio test (0.8).
3. RANSAC homography (threshold 2 px at full resolution).
4. Half-res → full-res: `H_full = S⁻¹ · H_half · S`, with `S = diag(0.5, 0.5, 1)`.
5. **Gates** (failure is recorded, never replaced by identity): inliers ≥ 100, inlier ratio ≥ 0.25,
   median residual ≤ 3 px, all corners map finitely, area scale change ≤ 25 %, corner shift ≤ 250 px.

**Validation independent of RANSAC:** 9 hand-picked static landmarks (crosswalk ends,
lane arrows, island tips). The frame is warped into the reference, and normalized cross-correlation
template matching measures the residual offset at each landmark. Results: 671 frames ok,
157 failed (from frame ~645 the drone zooms; 102 low inlier ratio, 55 too few inliers).
Accepted frames: landmark error p50 1.4 px, p95 4.0 px, max 8.1 px. The rejected frames'
candidate homographies are measurably worse (p50 4.7 px, max 16.6 px), so the gates reject real
failures. Evidence: `outputs/villahermosa/review/registration_check_{300,640,760}.jpg`.

Complexity per frame: ORB O(pixels), matching O(n·m) with n, m ≈ 4000 descriptors, RANSAC
O(iterations·matches). Measured ≈ 65 ms/frame p50 on CPU.

Alternatives: chaining to the previous frame (accumulates drift), keyframe re-anchoring
(would recover the zoomed tail; not done in this time box), optical flow, or ECC alignment.

### 1.5 Calibration (`src/calibration.py`, `scripts/calibrate.py`)

**Why not "4 points of a rectangle"?** The first attempt used a crosswalk quadrilateral. Its
4-point reprojection error was ~1e-15. That number is meaningless: 4 points give 8 equations for 8
unknowns, so any 4 points fit exactly. Independent validation exposed the failure: road-parallel lines
mapped up to 27° apart, and image corners fell beyond the horizon. Lesson: **calibration-point error
≠ accuracy**; always validate on data not used in the fit.

**Method used:**
1. Three manually traced lane edges along Paseo Tabasco (parallel on the road) → least-squares
   vanishing point via SVD (each line in Hessian form; minimise Σ(lᵢ·v)²). Line distances 1–2.3 px.
2. Assume zero roll → horizon is the horizontal line through the vanishing point (y = −211 px).
3. Assume pinhole K with f = 1070 px (≈ 84° horizontal FOV, typical drone camera), principal point at centre.
4. Plane normal in camera coordinates `n ~ Kᵀ (0, 1, −y_h)`. Rotate the camera virtually so n becomes
   the optical axis: `H_rect = K R K⁻¹` (pure-rotation homography). A view perpendicular to a plane is a
   similarity of that plane, so angles and ratios become correct *if the assumptions hold*.
5. Two reference points (west ends of the NW and SW crosswalks) fix origin, direction and unit via a
   similarity (complex-number form `z' = s z + t`). 1 nu = that distance. **Not metres.**

`p_plane ~ S · H_rect · p_ref = H_cal · p_ref`.

**Independent validation:** three other Paseo Tabasco lines (not used for the vanishing point) map to
87.9°, 87.4°, 85.0°, so they are parallel within 2.9° and within 5° of the expected axis. Sensitivity
to f = 900 or 1300 px: within 5.4°. Crossing gaps are unchanged under f variation; crossing angles
shift by 1–2° (§1.7).

**Degeneracy protection** (`src/geometry.py`): fewer than 4 points, non-finite values, duplicates,
3-of-4 collinear in *both* sets, ill-conditioned SVD (ratio of singular values), orientation reversal
(fold-over), and points beyond the horizon (homogeneous w ≤ 0 → NaN, never a wrong number).

**Non-planar exclusions:** the north sunken roadway and south underpass are below grade, so a
road-plane homography is wrong there. Their polygons are excluded from analysis and masked in
registration.

### 1.6 Contact point: centre vs bottom-centre

A homography is valid only for points *on* the road. A box gives no exact ground point.
- bottom-centre (cx, y₂): near the ground, but which edge of the car it is depends on heading. Its
  bias is about half the vehicle length along one axis and half the width along the other.
- centre (cx, cy): roughly above the vehicle's ground centroid in a steep overhead view. Its bias is
  mostly a constant outward radial shift, independent of heading.

Measured on Villahermosa: the two differ by p50 0.087 nu (p95 0.130). Jitter is similar (0.0139 vs
0.0143 nu/frame²). **Centre chosen** for its heading-independent bias. Crossing gaps change ≤ 0.07 s
between modes.

### 1.7 Trajectories (`src/trajectories.py`)

For each track, in frame order:
1. Contact point → `H_reg[t]` → `H_cal`. Sample valid only if registration ok, box not clipped by the
   image edge, inside the ROI, outside exclusions, and finite.
2. **Segmentation:** split at any invalid sample, at gaps > 5 frames, and at gaps containing a failed
   registration frame. No line is ever drawn across an occlusion, an excluded area or an invalid frame.
3. Gaps ≤ 5 frames: linear interpolation in the plane, flagged `interpolated=true`, `conf=null`.
4. Drop segments < 1 s.
5. **Savitzky–Golay** smoothing (window 7 = 0.23 s, quadratic). It is a local least-squares polynomial
   fit, so it preserves lines and quadratics exactly (tested). Edges use a polynomial fit, not padding.
   Max shift per segment: p50 0.013 nu, p95 0.026 nu.
6. Both unsmoothed and smoothed positions are kept; raw observations are in `trajectories_raw.json`.

Counts: 79,472 observations, of which 57,512 valid. 282 segments kept, 173 moving.

**Does smoothing create crossings?** Pairs at ≥ 30°: 12 smoothed vs 18 unsmoothed. All smoothed pairs
also exist unsmoothed (0 introduced). At any angle (0°): 3 low-angle pairs appear only after smoothing,
and 43 jitter-driven pairs disappear. All three introduced pairs are below the 30° heuristic, and
Phase 2 will report them that way.

Complexity: O(N) per track. The stage takes ~26 s, dominated by per-sample homography calls (could be
vectorized per frame).

### 1.8 Manual identity review (requested checks)

Tool: `scripts/review_tracks.py` → `outputs/villahermosa/review/`. Outputs:
- annotated MP4 per candidate (boxes, IDs, confidence, timestamps, centre dot, bottom-centre ring,
  cleaned sample re-projected into the frame, interpolated samples as squares, crossing point);
- contact sheets;
- filmstrips of 16 tracks (crop every 0.5 s over the whole life);
- HSV-histogram consistency (aid only);
- bird's-eye view and raw-vs-clean plot.

Results recorded in `configs/villahermosa_review.json`:
- **12** (dark-red car, 0–14.1 s): same vehicle throughout; ends under tree occlusion.
- **586** (= Phase 0B 2108): grey hatchback, *not white* (Phase 0B note corrected). Continuous,
  including across the 44-frame bridge; the white car queued behind it keeps its own ID.
- **66** (= Phase 0B 861) white sedan; **64** white/silver car; continuous.
- 4 neighbours + 8 random moving tracks: 10 continuous; 2 white passenger vans (1229, 1534) are
  *uncertain late* inside a cluster of identical vans. Their late samples mostly fall in the
  registration-failed tail anyway.
- HSV dips at frames ~300 occur in five tracks at once, which points to a global lighting or encoding
  change, not swaps.

**Track 12's three arrival times are three different places:** crossing points at 0.887, 0.997 and
1.047 nu along track 12's path. The time differences (0.98 s, 0.42 s) match the path distance divided
by its local speed (predicted 1.04 s, 0.41 s). This is consistent geometry, not jitter or selection.

Road-plane recalculation (centre, f = 1070, smoothed): 12×586 gap 2.49 s @ 48.9°, 12×66 5.52 s
@ 55.3°, 12×64 4.19 s @ 41.9°. All three survive every variant (contact point, f = 900 and 1300,
smoothed or not). These are **observed point-arrival time gaps**, not PET or a safety metric. Final
values come from Phase 2.

### 1.9 Limitations

- Normalized, assumption-based coordinates: level horizon and f = 1070 px are assumptions. Shape error
  is a few degrees, and there is no metric scale.
- Registration fails for the last ~19 % of the clip (zoom). Trajectories end there.
- Box centre ≠ true ground point: about 0.09 nu systematic offset, varying with vehicle height.
- The identity review is visual sampling (crop every 0.5 s), not frame-by-frame ground truth. Swaps
  between near-identical vehicles inside a 15-frame interval cannot be excluded completely.
- Pretrained COCO detection misses some vehicles from this altitude; IDs ≠ vehicle counts.
- One clip, one reference frame (`reference_frame = 0` only).


### 1.10 Phase 1 final checks (before checkpoint commit)

**Frame accounting.** 829 decoded frames = 1 reference (frame 0, identity by definition) +
671 registered `ok` + 157 `failed`. The earlier "671 + 157" omitted the reference frame.
`scene.json → registration.frame_status_counts` now records all three.

**The five initially failing tests.** Each was corrected from independent reasoning, not from program output:

| Test | Wrong expectation | Correction and reason |
|---|---|---|
| `test_vanishing_point_rectification_keeps_squares_square` | (synthetic camera bug) | The test's rotation matrix pitched the camera *up*, so the horizon fell below the image (y = 1240). For a camera pitched down by θ, the camera's down axis in level coordinates is (0, cos θ, −sin θ) and its forward axis is (0, sin θ, cos θ). So `y_cam = y cos θ − z sin θ` and `z_cam = y sin θ + z cos θ`, i.e. R = [[1,0,0],[0,c,−s],[0,s,c]]. With that fix, the code under test passed unchanged (squares come out side 0.1 nu with right angles, i.e. 1 m / 10 m reference). |
| `test_wrong_focal_length_distorts_shape...` | same camera bug | Same fix. |
| `test_similarity_from_two_points` | expected (30,10) → (−1,0) | The map sends the vector (0,20) to (0,1), so it is scale 1/20 with **no rotation**. Then (20,0) must go to (1,0). Expecting (−1,0) would have been a reflection, which a similarity excludes. |
| `test_reprojection_error_inf_for_invalid_points` | 2 points, one each side of the horizon | `apply_homography` decides "in front" by the majority sign of w. With a 1–1 tie the median is 0 and both points are marked invalid. The test now uses 3 points (2 in front), and the tie behaviour is documented as deliberately conservative. |
| `test_exclusion_zone_splits_track` | last valid frame 99 | x = 100 + 5f gives x = 600 at f = 100, which is exactly *on* the exclusion boundary. Shapely's `contains` excludes the boundary, so frame 100 is valid. The expectation was a counting error. |

**Threshold semantics** (read from the installed Ultralytics 8.4.233 source; guarded by
`src/tracking.check_threshold_config` and `tests/test_tracking_config.py`):

| Filter | Keeps |
|---|---|
| YOLO NMS | conf **>** 0.10 |
| ByteTrack stage 1 | score **≥** 0.25 |
| ByteTrack stage 2 | 0.10 **<** score **<** 0.25 |
| New track | score ≥ 0.25 |

A detector conf equal to `track_low_thresh` is the intended boundary: both filters drop exactly
the same boxes. Anything higher is rejected.

**Interpolation cannot bridge**, each case covered by a test in `tests/test_trajectories.py`:
- a failed registration frame (even inside a 2-frame gap);
- an excluded region (the sample is invalid, so the track splits);
- an occlusion longer than 5 frames;
- a change of track ID: no identity stitching exists, so different IDs are never joined.

### Knowledge check (Phase 1)

1. Why did a detector threshold of 0.25 silently disable part of ByteTrack?
2. In `p_plane ~ H_cal · H_reg[t] · p_t`, which matrix is applied first, and why must a failed
   frame return `None` instead of the identity?
3. Why is a 4-point calibration's reprojection error useless as an accuracy measure?
4. What two assumptions turn a vanishing point into a full rectification? What breaks if each is wrong?
5. Why does a homography preserve whether two paths cross, but not the gap between two points along a line?
6. Why can Savitzky–Golay smoothing never move a straight-line trajectory?
7. Why split a trajectory at a failed registration frame even when the gap is only 2 frames?
8. Track 12 meets three vehicles at three different times. How did we show these are three places
   rather than noise?

### Interview questions

- "Walk me through your coordinate pipeline from a pixel to the bird's-eye view."
- "How do you know your registration is correct? What did you measure that RANSAC didn't optimise?"
- "You tuned a tracker without ground truth. How did you avoid overfitting to ID counts?"
- "Your calibration isn't metric. Why is that acceptable, and what can and can't you claim?"
- "How would you make registration robust to the zoom at the end of the clip?" (keyframe
  re-anchoring, chaining with periodic re-registration, multi-scale features)
- "Which parts did you build, and which came from libraries or pretrained models?"
- "What is the complexity of your trajectory cleaning, and where is the real bottleneck?"

---

## Phase 2 — Crossing analysis and what-if simulation

### 2.1 Purpose and data flow

```
trajectories_clean.json ──► src/crossings.py ──► crossings.json ──► src/export.py ──► scene.json (events + simulation model)
                                  ▲
configs/villahermosa_review.json ─┘  (track identity review + events reviewed on video)
src/simulation.py: the what-if formula. Python is the reference implementation and test oracle; the dashboard uses the same formulas.
```
Run: `.venv/Scripts/python.exe -m src.process_video configs/villahermosa.json --stages crossings,export` (about 8 s;
no video processing). Everything in Phase 2 is **[Ours]**, using NumPy only.

### 2.2 Finding crossings: exact piece-by-piece intersection

A trajectory segment is a polyline of samples, one frame apart. For two segments A and B of
**different** tracks (moving segments only):

1. **Bounding-box rejection.** If the boxes don't overlap, the pair can't cross. This removes most pairs cheaply.
2. **Every piece of A against every piece of B**, vectorized as an (n−1)×(m−1) array. Each piece of A is
   `p + u·r` and each piece of B is `q + v·s`, with u, v ∈ [0, 1). Solving `p + u r = q + v s` with the
   2-D cross product `a×b = a_x b_y − a_y b_x` gives
   `u = ((q−p)×s)/(r×s)` and `v = ((q−p)×r)/(r×s)`.
   - It is a crossing if `r×s ≠ 0` and both parameters are in [0, 1).
   - The half-open interval prevents double counting when the crossing falls exactly on a shared sample.
3. **Arrival time** comes straight from the parameter: `t = t_i + u·(t_{i+1} − t_i)`. Linear interpolation
   between two frames is exact under constant velocity within 1/30 s.
   - Why not Shapely's `project`? It returns the *first* nearest point on the line, so for a path that
     passes near the same place twice it can choose the wrong pass. Piece parameters are unambiguous.
   - Phase 1's check used Shapely + `project`. The two implementations agree to 0.001 s on all three
     reviewed events, which is a useful cross-check.
4. **All intersections are kept**, so a pair can produce several events (tested with a sine path crossing a line 3 times).

**Special cases:**

| Case | Handling |
|---|---|
| parallel pieces (`r×s = 0`, not collinear) | no intersection |
| collinear overlap (same lane, following) | counted as `overlaps` in diagnostics; not an event (no single crossing point) |
| touching at an end of a segment | excluded by the endpoint rule (both arrivals must be ≥ 0.5 s from segment ends); start and end samples are the least reliable |
| zero-length pieces (stopped vehicle) | `r×s = 0`, so never a crossing; heading needs a displacement, otherwise skipped (`no_heading`) |
| same track, different segments | never compared (no identity stitching, no self-crossings) |

**Crossing angle.** The direction of travel is the displacement over ±0.5 s around the arrival time,
which is less noisy than one 1/30 s piece. The angle is `arccos(|h_a·h_b|)` ∈ [0°, 90°], i.e. between
undirected lines. Events below 30° are filtered out: they are near-parallel merges or same-lane
interactions, where "crossing point" is ill-defined.

**Deduplication.** Jitter can make two paths cross 2–3 times within a few hundredths of a unit. Candidates
of the same pair within 0.05 nu of each other *and* within 0.5 s in both arrival times are merged into one
event; the earliest is kept and `n_merged` records how many. Separate real crossings (e.g. a path that
weaves) differ in time and stay separate.

All thresholds (`min_angle_deg` 30, `endpoint_exclusion_s` 0.5, `heading_window_s` 0.5, `dedup_nu` 0.05,
`dedup_s` 0.5, `max_gap_s` 30) are **heuristics** in `configs/villahermosa.json → crossings`, not
validated values.

**Complexity:** O(P·n·m) for P pairs that pass the bounding-box test, each with n and m samples. For
Villahermosa: 173 moving segments, 1,813 raw intersection points, 7 s total.
Alternatives: a sweep-line (Bentley–Ottmann) or an R-tree would scale to many more tracks; not needed at this size.

### 2.3 Results (Villahermosa, centre contact point, f = 1070 px)

1,813 raw intersection points → 644 removed by the endpoint rule → 643 merged as duplicates → 503 below 30°
→ **23 events**. Four have both tracks identity-verified, and three were also checked on the annotated clips:

| Event | Pair | First | Gap | Angle | Review |
|---|---|---|---|---|---|
| E001 | 12 × 66 | 66 (4.62 s) | 5.52 s | 55.3° | identity + event on video |
| E002 | 12 × 586 | 12 (11.12 s) | 2.49 s | 48.9° | identity + event on video |
| E003 | 12 × 64 | 12 (11.54 s) | 4.19 s | 41.9° | identity + event on video |
| E004 | 12 × 244 | — | 5.62 s | 41.5° | identity only; event not reviewed |

The other 19 events involve unreviewed tracks. They are kept in the data with their review flags, so the
UI can show them as unreviewed.

### 2.4 What-if simulation (`src/simulation.py`)

For a road user with entry time `t_start` (first sample of its segment):

`t_new = t_start + (t_original − t_start) / k + d`, where k is the speed multiplier (> 0) and d the entry delay (s).

- This scales the user's whole observed motion in time about its entry moment. Stops and accelerations
  keep their shape and are compressed (k > 1) or stretched (k < 1). The path is unchanged.
- **Simulated gap** = `|t_new_a − t_new_b|`. `order_changed` flags when the other user now arrives first.
- **Animation** uses the inverse: at display time τ, show the observed position at
  `t_original = t_start + (τ − t_start − d)·k`. Show nothing outside the observed span (before simulated
  entry, after simulated exit).

**Assumptions** (exported in `scene.json → simulation.assumptions`):
1. Paths are fixed.
2. Nobody reacts: the other user keeps its observed timing.
3. k is relative; there are no physical speeds.

The output is a simulated arrival-time gap, never a collision prediction or risk score. Observed data are
immutable: functions return new values, and tests assert the inputs are unchanged.

**Why this model?** It is the simplest one that needs no physics. A constant-velocity re-simulation would
need metric speeds, which we don't have, and would discard the real stop-and-go profile. Car-following or
reaction models (e.g. IDM) would add parameters we can't calibrate from one clip.

### 2.5 Tests (Phase 2)

`tests/test_crossings.py` and `tests/test_simulation.py`. Expected values were computed by hand,
independently of the code:
- **Perpendicular:** A at 1 nu/s from the origin reaches (5,0) at t = 5; B enters at t = 2 at (5,−5) and reaches it at t = 7. Gap 2, angle 90°.
- **45° crossing:** gap 2, B first.
- **Three crossings of a sine path:** times π, 2π, 3π. The angle uses the ±0.5 s heading: `atan(2 sin 0.5) = 43.8°`.
- **No events:** parallel paths; collinear following (overlap reported); touching at an endpoint; same-track segments.
- **10° crossing:** filtered at 30°, found at 5°.
- **Jitter:** a triple crossing collapses to 1 event with `n_merged = 3`.
- **Simulation:** `0 + 5/2 + 1 = 3.5`; inverse round-trip; a 2 s delay closes a 2 s gap to 0; doubling B's speed gives `2 + 5/2 = 4.5` (order flips); invalid k is rejected; positions outside the span are None.
- **Regression:** the three reviewed Villahermosa events from a 36 KB fixture of their four segments
  (`tests/fixtures/`, CC BY-SA derived data, attributed). Gaps must match within 0.02 s and angles within 1°.

### 2.6 Limitations (Phase 2)

- Thresholds are heuristics. Results depend on cleaned paths that use the box centre, not true ground contact.
- Angles inherit the calibration's few-degree shape uncertainty. Gaps hardly change (≤ 0.07 s across variants).
- Only 3 events are reviewed on video, and only by contact sheet (every 10th frame).
- The simulation is kinematic bookkeeping, not traffic behaviour. Real drivers would react.
- Future work (not planned): event review for the remaining 20 events; interaction-aware simulation.

### Knowledge check (Phase 2)

1. Derive u and v for the intersection of two line pieces. What does `r×s = 0` mean geometrically?
2. Why are piece intervals half-open, [0, 1)?
3. Why compute arrival time from the piece parameter rather than projecting the point onto the whole path?
4. Why is the crossing angle computed over ±0.5 s rather than from the two pieces that intersect?
5. What does deduplication protect against, and how could it wrongly merge two real events?
6. Write the simulated arrival time for k = 0.5, d = −1, t_start = 2, t_original = 6. (Answer: 2 + 4/0.5 − 1 = 9.)
7. Why can't the simulator say whether a collision would have happened?

### Interview questions

- "How do you find every point where two trajectories cross, and what's the complexity?"
- "How did you handle overlapping or parallel paths?"
- "What does your 'gap' mean, and why isn't it post-encroachment time?" PET is defined on conflict areas
  with vehicle extents and specific entry and exit times. Ours is point arrival of a reference point in
  uncalibrated units, unvalidated against ground truth.
- "Your what-if model ignores driver reaction. When is that acceptable?" For an explanatory visual of
  timing sensitivity, yes; for any safety claim, no.
- "How did you test geometry code without ground truth?" Synthetic cases with closed-form answers,
  plus a regression on manually reviewed real events, plus an independent second implementation.

---

## Phase 3 — Static dashboard (React + TypeScript + Vite)

### 3.1 Architecture

No backend: `vite build` emits static files; the browser loads everything once.

```
scripts/prepare_demo_assets.py  (Python, no inference; reuses outputs/)
  └─► frontend/public/demo/  scene.json · overlay.json (per-frame tracker boxes) · birdseye.jpg + birdseye.json · footage.webm
frontend/src/
  App.tsx            loads the 4 files, owns all state (time, selected event, sim params, view)
  sim.ts             TypeScript port of src/simulation.py + time→position lookup
  geom.ts            3×3 homography inverse / multiply / apply
  components/
    VideoPanel.tsx   <video> + <canvas> overlay: boxes, A/B labels, crossing point projected into the frame
    BirdsEye.tsx     <canvas>: static layer (background, exclusions, all paths, events) + dynamic layer per frame
    Timeline.tsx     SVG: playhead, observed + simulated arrival markers, failed-registration hatching, seek
    EventPicker.tsx  three reviewed interactions as chips; other detections in a native <details>
    ScenarioPanel.tsx  "Rewrite": vehicle toggle, speed/entry sliders, Original vs Alternative scenario, explanation
```

**State flows one way:** `App` holds the state and passes it down as props; components report changes
through callbacks. No state library, router or chart library is needed for one screen. The only runtime
dependencies are React and React DOM.

### 3.2 Synchronization: the video is the master clock

- `requestVideoFrameCallback` reports the exact media time of every presented frame, and that time is
  stored as the app's `t`.
- `seeked` and `timeupdate` cover seeking while paused.
- `frame = floorIndex(frame_times_s, t)` is a binary search, O(log n).
- Each segment's position at `t` is a binary search over its sample times, interpolated between two
  neighbours that are one frame apart. Outside `[t_start, t_end]` nothing is drawn, so there are no
  stale positions.
- Video overlays use the raw tracker boxes. They are in video pixels, so they need no registration.
- The crossing point on the video uses `p_image ~ H_reg[t]⁻¹ · H_cal⁻¹ · p_plane`, and is drawn only
  when `H_reg[t]` exists.
- On failed-registration frames, both panels show a banner and the bird's-eye view shows no observed
  positions.

**Performance:** about 300 trajectories are drawn once into an off-screen canvas, the *static layer*.
Each frame copies it with one `drawImage` and adds the few moving elements. Redrawing every path 30
times per second would be wasteful.

### 3.3 Simulation data flow

```
slider → params {a, b}: {speed_multiplier k, entry_delay d}  (state in App)
  → simulateEvent(event, t_start_a, t_start_b, a, b)         → simulated arrivals, gap, order (Comparison, Timeline)
  → simulatedPosition(segment, τ = video time, p)            → dashed "SIM" ghost in the bird's-eye view
        = observed position at t_original = t_start + (τ − t_start − d)·k
```

- The observed event and trajectories are never changed: every result is computed fresh from immutable inputs.
- The video always shows the recording. Simulated data appear only as dashed amber elements labelled
  SIMULATED, and the comparison strip shows the two side by side.
- The speed slider is logarithmic (`k = 2^s`), so 0.5× and 2× sit symmetrically around 1×. It snaps to 0.05.
- **Parity:** `src/sim.test.ts` (Vitest) reuses the hand-computed cases from `tests/test_simulation.py`.
  For E002 with B at k = 1.5 and d = −2 s, the dashboard shows 10.96 s / 0.16 s / order changed; Python
  gives 10.964 s / 0.156 s / order changed.

### 3.4 UI redesign (portfolio presentation)

The first version read like an internal monitoring tool. The redesign changes presentation only; the
data, the maths and the components' logic are untouched.

- **The story is the layout.** A headline ("What if two seconds could change everything?") and a one-line
  pitch, followed by three numbered stages: 01 Reconstruct (footage and reconstructed scene), 02 Understand
  (pick an interaction), 03 Rewrite (a full-width scenario panel).
- **Plain language first, IDs second:** "Vehicle A / B", "Interaction 1–3", "Original / Alternative
  scenario". Track IDs stay as secondary text.
- **Visual hierarchy:**
  - The footage keeps 16:9 at a fixed height, and the reconstruction takes the remaining width.
  - In the reconstruction, the background is greyscale and dimmed (canvas `filter`), unrelated paths are
    drawn at 7 % opacity, and the active paths are thick with a glow.
  - The two video labels are small "A"/"B" tags on opposite corners, so they can't stack.
- **Secondary material** (pipeline, formula, assumptions, limitations, metadata) lives in a native
  `<details>`. Attribution and the motivation and limits line stay visible.
- **Honest framing:** the motivation is proactive traffic-safety analysis, but the UI says plainly that
  this explores timing only and does not predict accidents or score risk.
- The layout fits a 1920×1080 viewport exactly (verified: scroll size 1920×1080).

### 3.5 Perception view (photograph-free computed scene)

The earlier top-down view warped frame 0 onto the road plane. A homography is only correct *on* that
plane, so buildings, trees and vehicle bodies smeared outward, the far field was blurry and every vehicle
in it was frozen. The perception view draws only tracked data (`BirdsEye.tsx`):

- **Static layer:**
  - a dark grid (0.25 / 1 nu);
  - **observed traffic corridors**: every tracked position in the clip, stroked additively and blurred.
    Bright areas are where vehicles were tracked; nothing is drawn where none were. These are not road
    edges;
  - the two excluded below-grade roadways;
  - the selected vehicles' full recorded paths as faint dots.
- **Dynamic layer (each video frame):**
  - **other vehicles:** grey arrowheads pointing along the measured direction of travel over the last
    0.25 s, with 1 s fading trails. A vehicle moving less than 0.006 nu in that window is drawn as a
    small square;
  - **Vehicles A and B:** a glowing travelled path and a large arrowhead;
  - **alternative scenario:** a dashed "ghost" arrowhead (A′ / B′) at the retimed position;
  - **crossing point:** a reticle that flashes in a vehicle's colour for 0.5 s after it arrives.
- **Countdown panel:** "reaches crossing in X s" / "passed crossing" for A, B and any ghost, plus the
  recorded and alternative gaps. Recorded arrivals come from the event; alternative ones come from
  `simulateTime`.
- **Uniform scale:** one scale factor for x and y, so the plane is never stretched.
  - The whole-junction view frames the 2nd–98th percentile of all tracked positions.
  - The Interaction view frames the selected pair's paths.
- **Failed-alignment frames:** no live markers; the banner explains why.

**Uncertainty, stated in the UI:**
- **Box-centre bias** (median 0.087 nu). It differs per vehicle with height and orientation, so it can
  move both the crossing location *and* the arrival-time gaps.
- **Fragmentation:** 173 moving segments, median 3.1 s. In Interaction 2, Vehicle B's segment (586.2)
  only starts at 11.68 s, so its marker appears late even though its countdown is shown from the start.
- **Normalized units** (not metres).
- **Noise grows with distance:** median jitter is about 0.003 nu near the camera and 0.005 nu at the far
  east edge.

### 3.6 Limitations (Phase 3)

- Desktop-first. The layout targets 1920×1080 and isn't responsive for mobile.
- Demo assets (about 18 MB) are generated locally and excluded from Git. A deployment needs to ship them
  (Phase 4 decision).
- The bird's-eye background is frame 0 rectified. Moving vehicles in it are frozen at t = 0.
- Overlay boxes are raw tracker output, not the cleaned trajectories.

### Knowledge check (Phase 3)

1. Why is the video, not a JavaScript timer, the master clock? What does `requestVideoFrameCallback` add over `timeupdate`?
2. How do you draw a road-plane point on frame t of the video, and when must you refuse to?
3. Why split the bird's-eye canvas into static and dynamic layers?
4. Why is the speed slider logarithmic?
5. How does the UI prevent a viewer from thinking the video shows the simulated scenario?

### Interview questions

- "Walk me through what happens between a slider move and the screen updating."
- "How do you keep the overlays frame-accurate with the video?"
- "Why no state-management library?" (one screen, one owner of state, props down, callbacks up)
- "How do you know the TypeScript simulation matches the Python one?"

### 3.7 Flagship: Taiwan perception experience (final visual pass)

**Concept.** "What if every traffic camera could see the world like a self-driving car?" Flagship footage:
Pexels 9322364 (Taiwan). It is processed with the same pipeline as Villahermosa (`configs/taiwan.json` → `outputs/taiwan/`), with no new models.
Registration: 470/470 frames OK, landmark p95 2 px. Calibration: vanishing point from north–south lane lines; focal 1830 px
*estimated* from two vanishing points under a perpendicular-roads assumption (not measured).
Crossing events: **0**. Every raw path contact is same-lane following (0–6°), so the timing feature is not used here.

**What is computed vs stylized.**
- *Computed:* every vehicle position, trail and track ID (`scene.json`, pipeline output).
- *Stylized by hand:* the static map (`configs/taiwan_map.json`). Lane lines, crosswalks, islands and kerbs were traced in
  reference-frame pixels over a temporal-median background of the footage, then projected into the road plane with the
  scene's `H_cal` in the browser. It is a schematic for this single intersection, not a survey and not an automatic extraction.
- *Schematic:* vehicle body shapes and sizes (`SCHEMATIC_SIZE` in `frontend/src/perception/vehicles.ts`) are illustrative, not measured.

**Vehicle orientation (never presented as measured).**
1. Heading of travel is taken from the vehicle's own displacement over a ±6-sample window. It updates only when the
   displacement exceeds 0.012 nu, so a stopped car keeps its last reliable heading and is not spun by jitter.
2. The last heading carries forward into later segments of the same track.
3. If a track has no movement history, the long axis of its detection box is projected to the plane. The front is unknown,
   so the vehicle is drawn symmetric with a dashed outline (legend: "Front not determined").
4. Vehicles are drawn only while tracked. The only filled positions are the pipeline's flagged short-gap interpolations:
   dropouts of up to 5 missed frames are bridged linearly, and only when registration succeeded on those frames
   (Taiwan: 22 of 10,555 samples). Longer gaps split the track.

**The tilt.** `frontend/src/perception/view.ts` views the flat road plane from a virtual camera tilted 32°. That is a planar
projective map, so straight lane lines stay straight. The "roof" is a small screen-space lift for a 2.5D look. Neither is a
3D reconstruction, and there is no 3D engine.

**Interface.** One `<video>` is always mounted and is the master clock, even when the perception canvas covers it.
Original footage, detections and the perception scene are three layers over the same clock, so switching never changes
the timestamp (verified: 2.515 s in all three modes). The scrub bar holds its own value while dragging, because
programmatic seeks lag the pointer. Keys: Space play/pause, 1/2/3 modes, ←/→ frame step.
The Villahermosa timing what-if experiment is kept unchanged as a secondary "Timing lab" at `#/timing-lab`.

**Export fix.** Calibration uncertainty in `scene.json` now comes from each scene's config (`calibration.uncertainty`).
Values not established for a scene export as `null`. Villahermosa's 0.087 nu contact-point offset is no longer applied to
other scenes (`tests/test_export.py`).

**Wrocław validation (not used).** The 28–42 s excerpt of Pexels 36366105 was processed (`configs/wroclaw.json`). The 34 s bus
and the sedans diverge. The best contact (bus #74 × car #206) is 28.7° on the road plane: car #206 follows the bus through
the same turn, not a crossing. Result: 0 events; the criteria were not weakened.
