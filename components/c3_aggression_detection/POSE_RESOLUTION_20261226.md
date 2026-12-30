# Does additional pose detail create a timely warning opportunity?

No extra recording gained a correctly selected pair. The 1280 input improved repeated selections within the same recordings and lost usable upper-body observations. Neither setting crossed the frozen two-stage pair classifier's thresholds during the target windows. Retain the existing player.

## Matched CPU pilot

The audit reused the original 640 YOLO11n-Pose cache and generated a separate 1280 cache on 255 source frames including up to five preceding decision ticks per window. All 26 Re-DID recordings used their existing pre-contact clock. The detector weights, confidence, tracker, shot boundaries, pair model and development thresholds were fixed. A replay check reproduced the earlier 640 linked and selected pair indicators on every target tick.

Only 28 of 127 target ticks in eight recordings have publisher boxes for both participants. Missing boxes leave identity unassessed. They do not establish that a participant was absent. A match requires separate detections each overlapping its published box at IoU ≥ 0.5. A link requires previous observations. Upper-body coverage requires both shoulders, at least one elbow and one wrist per matched person at confidence ≥ 0.4. The pair classifier can select people even if this stricter joint check fails.

| Measure, ticks / distinct recordings | 640 | 1280 |
|---|---:|---:|
| Any linked pair, including bystanders | 31 / 8 | 36 / 11 |
| Both participants matched | 21 / 6 | 21 / 6 |
| Matched and linked | 20 / 6 | 18 / 6 |
| Linked with upper-body coverage | 20 / 6 | 14 / 5 |
| Highest scoring pair matched | 9 / 5 | 15 / 5 |
| Matched selection before an existing first warning or while silent | 3 / 3 | 8 / 3 |
| Any pair score above its fold threshold | 0 / 0 | 0 / 0 |

For the 21 recordings without a timely first warning from the existing combined player, the correct pair was selected on 8 versus 13 ticks in the same four recordings. Recording 001 already had an earlier warning. Only 003, 029 and 030 remained eligible. The six additional matched selections across all recordings came from 005, 029 and 030. In 005 the existing player had already warned.

The 1280 detector took 224 ms median and 343 ms at the 95th percentile on this CPU. Adding only each frame's measured detection time left seven matched opportunities across two recordings. This optimistic timing check excludes decoding, tracking, queuing, model inference and alarm delivery. The peak pair score across target ticks decreased from 0.4234 to 0.4086.

## Interpretation

The published start was used to sample these windows retrospectively. This cannot establish online recall or false alarms per hour. No control-rate claim, new labels, model changes or production integration. Further work should prioritise action-specific evidence that can operate with a single visible person, with explicit abstention when identity or timing is uncertain. Any candidate needs full-prefix replay and long normal controls before comparing systems.

## Reproduction

Run from the component directory with the earlier pose caches, publisher archives and frozen heads. The first command reuses saved detections if available. Per-tick and per-recording data are in outputs/pose_resolution_20261226/pairs.csv and opportunity.csv. The targeted suite passed 395 tests.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.pose_resolution_pilot
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.pose_resolution_review
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.pose_window_opportunity
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_posture_bag.py','tests/test_pair_path.py','tests/test_normal_contrast.py','tests/test_contrast_player.py','tests/test_transition_rescue.py','tests/test_motion_tiles.py','tests/test_motion_recurrence.py','tests/test_single_pass_player.py','tests/test_long_motion_controls.py','tests/test_shifted_recurrence.py','tests/test_paired_tiles.py','tests/test_participant_map.py','tests/test_change_residual.py','tests/test_articulation.py','tests/test_ut_player.py','tests/test_pose_resolution.py','tests/test_omission_trial.py','tests/test_common_controls.py','tests/test_phase_controls.py','tests/test_phase_check.py','tests/test_phase_player.py','tests/test_reference_guard.py','tests/test_rgb_rescue.py','tests/test_rgb_rescue_gate.py','tests/test_vsd_rank.py','tests/test_xd_fixed_pair.py','tests/test_xd_sound_trial.py','tests/test_scene_surprise.py','tests/test_local_contrast_flow.py','tests/test_alarm_evidence.py','tests/test_c3_alarm_study.py','tests/test_ucf_fixed_transfer.py','tests/test_pair_rank.py','tests/test_pair_persistence.py','tests/test_restart_diagnostics.py','tests/test_restart_challenge.py','tests/test_v1_delivery_pair.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```
