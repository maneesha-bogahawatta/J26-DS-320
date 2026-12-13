# Detection and tracking recovery experiment

12 December 2026. All twelve complete recordings were reprocessed on CPU into separate pose caches. New detection settings improved some tracking coverage but did not recover a 1–3-second warning.

## Changes

The original detector confidence cutoff was 0.25. The installed ByteTrack configuration supports a low-confidence association stage starting at 0.10, so detections below 0.25 were filtered before that stage. The new global configuration uses detector confidence 0.10 and image size 960, compared with the original 640. Tracker thresholds, YOLO11n-Pose weights, 15 fps sampling and causal keypoint preprocessing are preserved. The detector settings are now recorded in cache metadata and affect cache identity. Defaults remain available for existing callers.

Lower detector confidence supplies additional observations for association. It does not guarantee new tracks, since track initialization has its own threshold. Larger input size also cannot recover evidence absent from a view. The two changes were evaluated together. Their individual contributions were not isolated. [Ultralytics tracking documentation](https://docs.ultralytics.com/modes/track/)

The frozen interaction checkpoint and ST-GCN checkpoint were evaluated with their original thresholds. The interaction model was not retrained on the new input distribution. The comparison isolates the combined preprocessing change on existing models. Existing caches and checkpoints were retained. Full sources were used from frame zero to EOF with no contact-specific detector settings. No locked test source was used.

## Results

Four full fight recordings have previously been evaluated as excerpts and full recordings. A fifth has only 2.862 seconds before first contact and is reported separately. These are reused research diagnostics.

| Model and input | Primary timely warnings | Short-history timely warnings | Alarms / 1,872 benign seconds | Observed alarms/hour | Usable benign decisions |
|---|---:|---:|---:|---:|---:|
| Interaction, original tracking | 0/4 | 0/1 | 0 | 0.00 | 782/4,680 |
| Interaction, new tracking | 0/4 | 0/1 | 1 | 1.92 | 825/4,680 |
| ST-GCN, original tracking | 0/4 | 0/1 | 34 | 65.38 | 1,648/4,680 |
| ST-GCN, new tracking | 0/4 | 0/1 | 12 | 23.08 | 1,380/4,680 |

The interaction model's usable benign coverage rose from 16.71% to 17.63%. ST-GCN coverage fell from 35.21% to 29.49%. Changes in abstention contribute to interpreting the lower ST-GCN alarm count. The long 768-second control supplied no usable pair scores and therefore no interaction warnings. Its ST-GCN alarms fell from 24 to 1.

ST-GCN emitted seven off-window warnings on the four primary fight recordings with new tracking, compared with three previously. On the short-history recording it emitted zero, compared with one previously. The interaction model emitted no warnings anywhere in these five fight recordings.

## Warning-window two-person tracking

| Recording | Original frames with >=2 tracks | New frames with >=2 tracks | Observable target frames |
|---|---:|---:|---:|
| pos_008_small | 0 | 0 | 31 |
| pos_022_small | 0 | 5 | 31 |
| pos_025_small | 0 | 0 | 30 |
| pos_030_small | 30 | 30 | 31 |
| pos_011_small | 0 | 0 | 28 |

Both people were recovered briefly in one additional recording. Three recordings still had no frame with two tracks in the target interval. More tracks are an automated coverage measure. Human-verified tracking accuracy and identity-switch rate were not measured. This experiment does not establish reliable early warning or justify promoting the candidate.

## Verification and artifacts

18 tests passed, covering detector argument propagation, cache separation and reuse, causal pose handling, future independence, missing joints, identity resets and pair coverage. Independently recounting emitted warnings from both models' CSVs matched the result files.

The first multi-source runs stopped because the existing immutable JSON writer refused to overwrite progress.json. Progress is now stored per source. The completed caches were reused when resuming. Original plans and resumed runner hashes are saved. The test harness also needed a workspace Ultralytics settings directory due to restricted access to the user settings directory.

Implementation is in src/pose_sequences.py and src/rebuild_interaction_tracking.py. Results, plans, per-frame caches, source receipts and score timelines are under outputs/tracking_recovery_v1/expanded, coldstart and long_control.

## PowerShell reproduction

These commands require the workspace Python runtime prepared previously. Use fresh output directories.

```powershell
Set-Location 'C:\Users\Kulanjana\Downloads\J26-DS-320\components\c3_aggression_detection'
$python = (Resolve-Path '..\..\outputs\c3_cpu_runtime\python311\python.exe').Path
$tag = Get-Date -Format 'yyyyMMdd_HHmmss'
& $python -B -m src.rebuild_interaction_tracking --cohort expanded --out "outputs/tracking_$tag/expanded"
& $python -B -m src.rebuild_interaction_tracking --cohort coldstart --out "outputs/tracking_$tag/coldstart"
& $python -B -m src.rebuild_interaction_tracking --cohort long_control --out "outputs/tracking_$tag/long_control"
$env:YOLO_CONFIG_DIR = (Resolve-Path 'outputs/tracking_recovery_v1').Path
& $python -B -c "import sys; sys.path.insert(0,'data/phase1_work/testdeps'); import pytest; raise SystemExit(pytest.main(['-q','-p','no:cacheprovider','tests/test_tracking_recovery.py','tests/test_interaction_cpu.py','tests/test_pose_dataset.py','tests/test_causal_pose.py']))"
```
