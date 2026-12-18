# Stronger pose model and pair-tracking screen — 12 December 2026

## Fixed comparison

The prior CAVIAR pilot showed that YOLO11n-Pose with the development-selected 0.10 detection confidence and 960 input size still had poor pose coverage. The [official YOLO11 table](https://docs.ultralytics.com/models/yolo11) reports better COCO pose mAP for YOLO11s-Pose (58.9 versus 50.0 for nano), but that benchmark does not establish performance on distant CCTV people. The official `yolo11s-pose.pt` release was saved under `weights/pose_candidates/` (SHA-256 `1060bda4a27012060eca246f9b2adeea22eabb045a1e58f8d229be29b7ebc2ba`). It loads as a COCO 17-keypoint pose model.

The six source videos, eight-second ranges, 15 FPS sampling, ByteTrack, 0.10 detection confidence, 960 input size and causal preprocessing were fixed. Only the pose weights changed. No labels were fitted, no threshold was tuned, and no locked test item was accessed. Separate caches and the hash-linked comparison are in `outputs/caviar_pose_s_coverage_v1/`.

## Pose coverage

| Scene | YOLO11n usable decisions | YOLO11s usable decisions | Usable decisions 1–3 s before fighting, n → s |
|---|---:|---:|---:|
| Fight_Chase | 0/40 | 26/40 | 0/10 → 9/10 |
| Fight_RunAway1 | 15/40 | 28/40 | 6/10 → 7/10 |
| Fight_RunAway2 | 0/40 | 24/40 | 0/10 → 6/10 |
| Fight_OneManDown | 23/40 | 30/40 | 9/10 → 7/10 |
| Meet_WalkTogether1 | 24/40 | 31/40 | — |
| Meet_WalkTogether2 | 11/40 | 36/40 | — |

Fight-scene usable scores rose from **38/160 to 108/160**, and target-window coverage from **15/40 to 29/40**. These counts mean that at least one pose passed the existing runtime gate. They do not show whether the people who later fight were both tracked.

## Publisher-box audit of the two future fighters

The [CAVIAR XML](https://groups.inf.ed.ac.uk/vision/DATASETS/CAVIAR/CAVIARDATA1/) gives person IDs and boxes for the two people in the later `fighters/joining` group. `src.audit_caviar_pair_tracking` used those IDs **only after inference** to evaluate the caches. In each 1–3-second window before the published fighting-state boundary, it matched the two ground-truth boxes to distinct tracked boxes using one-to-one assignment at IoU ≥ 0.30. Each scene has 31 sampled frames, two published fighters per frame. XML frame and cache indices were compared directly. The five-to-seven extra decoded MPEG frames occur after the XML range; precise physical-contact timing remains unverified.

| Scene | Matched fighter boxes, n → s (of 62) | Frames with both fighters matched, n → s (of 31) |
|---|---:|---:|
| Fight_Chase | 0 → 1 | 0 → 0 |
| Fight_RunAway1 | 20 → 12 | 0 → 0 |
| Fight_RunAway2 | 0 → 0 | 0 → 0 |
| Fight_OneManDown | 37 → 36 | 11 → 11 |
| **Total** | **57 → 49 / 248** | **11 → 11 / 124** |

At a relaxed IoU ≥ 0.10, both-fighter frames were 12 → 13; at IoU ≥ 0.50, they were 2 → 5. The conclusion holds across thresholds: the larger model finds more usable *skeletons*, but does not reliably recover the *two people of interest*. It often detects another person or only one fighter. Thus the pose-coverage gain does not justify retraining the interaction model yet.

The ST-GCN checkpoint stores the exact YOLO11n-Pose weights hash in its feature contract. The first attempted YOLO11s score run correctly failed with `Pose cache preprocessing differs from checkpoint`. The pilot runner now rejects incompatible pose weights **before** extraction unless `--coverage-only` is specified. No off-contract violence scores were generated, and the checkpoint and dashboard default were not changed.

## Reproduce and verification

From `components/c3_aggression_detection` in PowerShell, use fresh output paths:

```powershell
$py = '..\..\outputs\c3_cpu_runtime\python311\python.exe'
& $py -m src.caviar_pose_recovery_pilot `
  --weights weights/pose_candidates/yolo11s-pose.pt `
  --reference outputs/caviar_pose_recovery_v1/comparison.json `
  --coverage-only --out outputs/caviar_pose_s_coverage_recheck
& $py -m src.audit_caviar_pair_tracking `
  --small outputs/caviar_pose_s_coverage_recheck/comparison.json `
  --out outputs/caviar_pose_s_coverage_recheck/pair_tracking.json
```

The receipt confirms matching publisher source hashes, the same six scenes and the unchanged ST-GCN checkpoint. The pair-audit and tracking-recovery tests passed **5/5**. The next meaningful data/model experiment needs reliable target-pair detection, measured against independent scenes, before fitting a new pose-based warning head. The current pilot supplies no verified first-contact recall or false alarms per hour.

## Label-blind overlapping-tile detection screen

On 13 December 2026 a further diagnostic compared full-frame YOLO11s-Pose detection at 960 pixels with nine overlapping half-frame tiles at 640 pixels. The 3×3 tile positions and 50% overlap were fixed for all four fight videos; published future-fighter IDs were used only to evaluate detections, never to choose a tile or as model input. Ten evenly spaced frames per scene were sampled from 1–3 seconds before the published fighting state. Tile boxes were returned to full-frame coordinates and duplicate boxes suppressed at IoU > 0.5. Distinct detections were matched to the two published fighter boxes at IoU ≥ 0.3. This measures **detection only**, without temporal tracking, pose quality, ST-GCN scores or alerts.

| Scene | Matched fighter boxes, full → tiles (of 20) | Frames with both fighters, full → tiles (of 10) |
|---|---:|---:|
| Fight_Chase | 4 → 9 | 0 → 0 |
| Fight_RunAway1 | 5 → 12 | 0 → 2 |
| Fight_RunAway2 | 3 → 9 | 0 → 0 |
| Fight_OneManDown | 19 → 19 | 9 → 9 |
| **Total** | **31 → 49 / 80** | **9 → 11 / 40** |

The inference stage took **15.13 seconds** for 40 full frames versus **50.32 seconds** for their 360 tiles, about **3.3×** as long on this CPU. Tiling recovered more individual boxes but still failed to detect both future fighters in two scenes and recovered both in only two additional frames overall. The larger detection count can also include irrelevant people; this screen does not establish better tracking or violence warnings. It therefore does not justify adding tiling to the dashboard or retraining the interaction model. `src.caviar_tile_detection_screen` and `outputs/caviar_tile_screen_v1/comparison.json` preserve the source hashes and per-scene timings. Five focused detection and matching tests passed.

```powershell
$py = '..\..\outputs\c3_cpu_runtime\python311\python.exe'
& $py -m src.caviar_tile_detection_screen --out outputs/caviar_tile_screen_recheck
```
