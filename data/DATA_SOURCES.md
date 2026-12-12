# Data sources, licences and publication rights

Raw footage is **never committed** (`data/raw/` is git-ignored). Download commands are given
so the pipeline is reproducible. This is a practical summary, not legal advice.

## Rights matrix

"Process locally" = run detection/tracking on a local copy. "Publish" = public repo,
deployed demo page, LinkedIn video.

| Source | Licence | Process locally | Publish raw clip | Publish annotated video / screenshots / demo | Status |
|---|---|---|---|---|---|
| **Taiwan intersection (Pexels 9322364)** | Pexels License | ✅ | ❌ standalone redistribution (keep out of Git) | ⚠️ Transformed demo/annotated media: our reading of the licence, not explicit | **Flagship (selected 2026-12-11)** |
| Villahermosa (Commons) | CC BY-SA 4.0 | ✅ | ✅ with attribution, BY-SA | ✅ with attribution; derived media must be CC BY-SA 4.0 | Technical reference fixture |
| Gaithersburg (Commons) | CC BY 4.0 | ✅ | ✅ with attribution | ✅ with attribution, indicate changes | Dev fixture / fallback |
| Pexels 3121459, 36304379, 40610787 | Pexels License (ToS 2026-10-20) | ✅ | ❌ "Standalone" distribution prohibited (incl. resized/cropped) | ⚠️ Likely OK if transformed into a new work (our reading, not explicit) | Rejected (technical) |
| Montreal Pie-IX, Chiang Mai (Commons) | CC BY-SA 4.0 | ✅ | ✅ | ✅ BY-SA | Rejected (camera moves) |
| inD (leveLXData) | Non-commercial, application | n/a | ❌ no redistribution | ❌ only abstract derivatives | Rejected (no video) |
| AI City Challenge 2020 | Not stated; password-gated | n/a | ❌ not granted | ❌ not granted | Rejected |
| Waterloo multi-agent (intersection) | Not stated | n/a | ❌ not granted | ❌ not granted | Rejected |

## Taiwan intersection — flagship footage

- Title: "An aerial view of a busy intersection with cars and trucks". Creator: 友杰 傅 (Pexels).
- Page: https://www.pexels.com/video/an-aerial-view-of-a-busy-intersection-with-cars-and-trucks-9322364/
- Licence: Pexels License (https://www.pexels.com/license/). Free to use and modify; attribution not required
  (given anyway); no selling of unaltered copies; no redistribution on other stock platforms. The raw file
  stays out of Git; the repository links to the source instead.
- File used: 1920x1080, 29.97 fps, 471 frames (15.7 s), unmodified Pexels download, stored as
  `data/raw/pexels/taiwan_9322364_1080p.mp4`.
- Download: `curl -L -o data/raw/pexels/taiwan_9322364_1080p.mp4 "https://videos.pexels.com/video-files/9322364/9322364-hd_1920_1080_30fps.mp4"`
- **Public hosting: undecided.** A deployed demo would serve this MP4. The licence forbids stand-alone redistribution, and re-encoding it does not by itself settle that question. Decide before any deployment (see HANDOFF.md, release status).
- Derived static map: `configs/taiwan_map.json` is a hand-traced schematic of this intersection, drawn over the footage (a transformed derivative; the footage itself is not redistributed).
- Credit line: *Footage: "An aerial view of a busy intersection with cars and trucks" by 友杰 傅, Pexels (Pexels License). Annotated and reconstructed by Intersection Intelligence.*

## Villahermosa — technical reference fixture

- Title: "Ruiz Cortines y Paseo Tabasco" — drone video of the intersection of Boulevard Adolfo
  Ruiz Cortines and Paseo Tabasco, Villahermosa, Tabasco, Mexico (recorded 2024-09-09).
- Author: ProtoplasmaKid (own work). Licence: CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0).
- Page: https://commons.wikimedia.org/wiki/File:Ruiz_Cortines_y_Paseo_Tabasco.webm
- Original 3840x2160, 27.7 s, 67 MB. Used: Commons 1080p VP9 transcode, 29.97 fps, 829 frames.
- Download:
  `curl -A "intersection-intelligence/0.1" -o data/raw/villahermosa_1080p.webm "https://upload.wikimedia.org/wikipedia/commons/transcoded/0/03/Ruiz_Cortines_y_Paseo_Tabasco.webm/Ruiz_Cortines_y_Paseo_Tabasco.webm.1080p.vp9.webm"`
- Attribution line: *"Ruiz Cortines y Paseo Tabasco" by ProtoplasmaKid, CC BY-SA 4.0, via Wikimedia Commons. Modified: re-encoded, stabilised, annotated with detections and trajectories.*
- Notes: visible commercial signage (KFC, Santander, OfficeMax, Office Depot) is incidental —
  never imply endorsement. Pedestrians are tiny; no faces or plates are legible at 1080p.
  ShareAlike applies to derived media (videos, screenshots), not to our source code.

## Gaithersburg — development fixture

- "MD-355 and MD-124 Gaithersburg MD 2022-07-30 11-07-03 1" — G. Edward Johnson, CC BY 4.0.
- Page: https://commons.wikimedia.org/wiki/File:MD-355_and_MD-124_Gaithersburg_MD_2022-07-30_11-07-03_1.webm
- Original 7680x4320, 65.9 s. Used: 1080p VP9 transcode, 29.97 fps, 1974 frames.
- Download:
  `curl -A "intersection-intelligence/0.1" -o data/raw/gaithersburg_1080p.webm "https://upload.wikimedia.org/wikipedia/commons/transcoded/9/9b/MD-355_and_MD-124_Gaithersburg_MD_2022-07-30_11-07-03_1.webm/MD-355_and_MD-124_Gaithersburg_MD_2022-07-30_11-07-03_1.webm.1080p.vp9.webm"`

## Model and software

- Ultralytics package and YOLO11 weights: AGPL-3.0. Ultralytics' licence page states
  "All Ultralytics YOLO trained models fall under the AGPL-3.0 License by default" and that
  compliance means "publicly releasing the complete corresponding source code for the entire
  derivative work". The page makes no claim over inference outputs; AGPL §2 covers output
  only if it is itself a covered work. Commercial or closed-source use requires an
  Ultralytics Enterprise licence. Final repository licensing is pending user confirmation.
