# Does camera orientation change who can be tracked before a fight?

**Development study, 30 December 2026.** A 90° clockwise correction recovered more paired observations in this camera. The retrieval model still missed all four CAVIAR fighting-state starts. Keep the existing dashboard and checkpoint unchanged.

## Matched CPU comparison

Four acted fight prefixes and two eight-second meeting controls from the existing CAVIAR pilot. At each 400 ms tick, run YOLO11s-Pose at 960 pixels and confidence 0.10 in each view independently. The comparison uses raw person detections with the same mutual association in both arms. No ByteTrack cache filtering in this table. Rotate publisher rectangles into the corresponding image coordinates for scoring only. One-to-one matching uses IoU ≥ 0.30. The 20 ticks fall 1–3 seconds before the publisher's fighting state.

| Measure | Original | Clockwise |
|---|---:|---:|
| Matched participant observations | 17/40 | 23/40 |
| Ticks with both participants detected | 3/20 | 6/20 |
| Ticks with both matched and pair history available | 1/20 | 5/20 |
| Timely first warnings | 0/4 | 0/4 |
| Meeting warnings in 16 seconds | 0 | 0 |

Four of five recovered history ticks came from Fight_OneManDown. Fight_Chase and Fight_RunAway2 still had none. Rotation was suggested by visual inspection of the development footage after the first experiment. It is camera-specific and requires independent validation. No new participant or contact labels were made. This small control sample cannot establish a low hourly false alarm rate.

## What failed

The retrieval bank uses 20 UT-Interaction sequences and existing automatic action-to-pair attribution. It contains 173 physical, 114 social, 503 competing and 3,735 quiet pair observations. For each pair, compare 20 geometry and motion features to the closest example in each training recording. Require three physical votes among the five nearest distinct recordings on two consecutive ticks of the same pair. No pose-confidence or joint features enter the distance. Holding out each UT scene in turn gave eight premature first warnings and twelve silent recordings before the first physical action.

In a separate CAVIAR diagnostic, replacing detections with all published boxes, stripping IDs and retracking yielded 11/20 matched pair-history ticks. None received even one physical vote. Dense association and background subtraction also yielded no timely warning. These experiments show a second problem beyond missing boxes. The nearest UT examples for the relevant trajectories did not represent physical actions. The strong imbalance toward quiet examples is a candidate explanation. A next experiment should compare class-conditional distances and held-scene calibration on UT before rechecking transfer.

Published action starts are proxies. Neither the UT nor CAVIAR measurements establish first-contact recall. They cannot be compared directly with Re-DID V1 numbers. No locked test data used. No operational alerts enabled.

## Reproduce from Component 03

```powershell
$py = '../../outputs/c3_cpu_runtime/python311/python.exe'
& $py -B -m src.fixed_pair_memory
& $py -B -m src.fixed_foreground
& $py -B -m src.fixed_orientation
& $py -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fixed_pair_memory.py','tests/test_dyad.py','tests/test_caviar_pair_tracking.py','tests/test_caviar_tile_detection_screen.py']))"
```

24 focused tests passed. Plans, per-scene traces and report.json are under outputs/fixed_pair_memory_v1, outputs/fixed_foreground_v1 and outputs/fixed_orientation_v1. Existing results are protected against different-content overwrites.
