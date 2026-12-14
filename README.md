# Intersection Intelligence

**What if every traffic camera could see the world like a self-driving car?**

Intersection Intelligence turns ordinary drone footage of a real intersection into an autonomous-driving-style
perception scene. A pretrained detector and tracker follow the vehicles they can see. Camera motion is compensated,
the tracks are projected onto an estimated road plane and replayed over a schematic map, in sync with the original video.

| Original footage | AI detection & tracking | Perception scene |
|---|---|---|
| ![Original footage](docs/media/1_original_footage.jpg) | ![Detections](docs/media/2_detections_tracking.jpg) | ![Perception scene](docs/media/3_perception_scene.jpg) |

A secondary **Timing lab** replays a recorded crossing interaction from a reference scene. It lets you retime one
vehicle along its own recorded path.

![Timing lab](docs/media/5_timing_lab.jpg)

**Stack:** Python · OpenCV · Ultralytics YOLO11n · ByteTrack · NumPy · React · TypeScript · Vite · Canvas 2D · pytest · Vitest.
CPU only, pretrained weights only, static site with no backend.

## What the scene is made of

| Layer | How it is produced |
|---|---|
| **Vehicle trajectories:** computed | YOLO11n detections, linked by ByteTrack into anonymous track IDs. Positions are mapped to the first frame to cancel drone drift, then projected onto the road plane and lightly smoothed. Detection dropouts of up to 5 frames (about 0.17 s) are bridged by straight-line interpolation and flagged; longer gaps split the track and are never filled. In the Taiwan scene, 22 of 10,555 positions (0.2%) are interpolated. |
| **Road-plane calibration:** estimated | A homography from vanishing points of painted lane lines, with an *assumed* camera model. The Taiwan focal length is estimated from two vanishing directions, assuming perpendicular roads. Units are normalized, not metres. |
| **Road map:** traced by hand | Lane lines, crosswalks, islands and kerbs were traced manually for this single intersection over the footage (`configs/taiwan_map.json`) and projected with the same calibration. A schematic, not a survey and not an automatic extraction. |
| **Vehicle rendering:** schematic | Body shapes and sizes are illustrative, not measured. Heading comes from each vehicle's own movement and is held while it is stopped. Vehicles that never moved are aligned to their detection box and drawn with a dashed outline, because their front is unknown. The tilted camera is a presentation of the flat plane, not a 3D reconstruction. |

## How it works

```
video → YOLO11n detection → ByteTrack IDs → ORB+RANSAC registration to frame 0
      → vanishing-point calibration → cleaned road-plane trajectories → crossing events → scene.json
                                                                                   │
            React/TypeScript static site (the <video> element is the master clock) ◄┘
            ├─ Perception (default): footage · detections · scene, one shared timestamp
            └─ Timing lab (#/timing-lab): crossing events + fixed-path retiming
```

- `src/`: the pipeline stages, run by `src/process_video.py` with one JSON config per scene in `configs/`.
- `frontend/src/perception/`: the canvas renderer, tilted view and vehicle orientation.
- `frontend/src/App.tsx`, `components/`, `sim.ts`: the Timing lab.
- Data format: `docs/DATA_CONTRACT.md`. Design decisions, experiments and trade-offs: `docs/LEARNING.md`.

### Timing lab: fixed-path counterfactual retiming, not prediction

The Timing lab moves a vehicle **along its own recorded path** with the time transform `t' = t_start + (t − t_start)/k + d`,
where `k` is a speed multiplier and `d` an entry delay. It shows when each vehicle would reach the recorded crossing
point. It does not predict accidents or behaviour, and it simulates no reactions or physics. The reported gap is a
point-arrival time gap, not post-encroachment time, time-to-collision, a collision probability or a safety score.

## Run it

Requirements: Python 3.11, Node 20+. Each scene takes a few minutes of CPU time.
The commands below are for a Bash shell (on Windows, use Git Bash). They use the Windows virtual environment
path `.venv/Scripts/python.exe`; on macOS/Linux, use `.venv/bin/python` instead.

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu torchvision==0.29.2+cpu
.venv/Scripts/python.exe -m pip install -r requirements.txt          # yolo11n.pt downloads on first use

# Footage is not in the repository (see data/DATA_SOURCES.md)
mkdir -p data/raw/pexels
curl -L -o data/raw/pexels/taiwan_9322364_1080p.mp4 "https://videos.pexels.com/video-files/9322364/9322364-hd_1920_1080_30fps.mp4"
curl -A "intersection-intelligence/0.1" -o data/raw/villahermosa_1080p.webm "https://upload.wikimedia.org/wikipedia/commons/transcoded/0/03/Ruiz_Cortines_y_Paseo_Tabasco.webm/Ruiz_Cortines_y_Paseo_Tabasco.webm.1080p.vp9.webm"

# Pipeline → outputs/<scene>/, then demo assets → frontend/public/demo/ (both git-ignored)
.venv/Scripts/python.exe -m src.process_video configs/taiwan.json --stages all
.venv/Scripts/python.exe -m src.process_video configs/villahermosa.json --stages all
.venv/Scripts/python.exe scripts/prepare_demo_assets.py configs/taiwan.json taiwan
.venv/Scripts/python.exe scripts/prepare_demo_assets.py configs/villahermosa.json

cd frontend && npm ci
npm run dev        # http://localhost:5173/
npm run build      # static site in frontend/dist/

# Tests
.venv/Scripts/python.exe -m pytest tests -q
cd frontend && npm test
```

Controls: Space play/pause, 1/2/3 switch views, ←/→ step one frame, drag the timeline to scrub.

## Limitations

- **Coverage:** detection and tracking miss some vehicles. Vehicles at the frame edge are clipped, short tracks are
  dropped and tracks fragment, so the scene shows fewer vehicles than the footage. Track IDs are anonymous tracker IDs,
  not verified vehicle counts.
- **Calibration:** approximate, under an assumed camera model. Positions use bounding-box centres, which can shift paths,
  crossing locations and arrival-time gaps. The hand-traced map and the vehicles do not line up exactly.
- **Taiwan scene:** no qualifying crossing events (only same-lane following), so the flagship shows perception only.
  The Timing lab uses the Villahermosa reference scene.
- **Privacy:** no facial recognition or licence-plate reading.

## Licence and attribution

- **Code:** [GNU AGPL-3.0](LICENSE). Ultralytics YOLO and the YOLO11n weights are also AGPL-3.0; the weights are used
  unmodified, with no custom training.
- **Third-party footage and derived media are *not* covered by the code licence:**
  - Taiwan: "An aerial view of a busy intersection with cars and trucks" by 友杰 傅,
    [Pexels](https://www.pexels.com/video/an-aerial-view-of-a-busy-intersection-with-cars-and-trucks-9322364/),
    [Pexels License](https://www.pexels.com/license/). Not redistributed in this repository.
  - Villahermosa: "Ruiz Cortines y Paseo Tabasco" by ProtoplasmaKid,
    [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Ruiz_Cortines_y_Paseo_Tabasco.webm), CC BY-SA 4.0.
    Derived media (for example the Timing lab screenshot) are CC BY-SA 4.0. Modified: re-encoded, stabilised and annotated.
- Provenance and rights analysis: [`data/DATA_SOURCES.md`](data/DATA_SOURCES.md).
