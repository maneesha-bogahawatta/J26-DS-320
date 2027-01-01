# CPU first-warning delivery on Re-DID

The experimental player delivered four timely first warnings across 26 development recordings (15.38%). Three first warnings were premature and 19 recordings had no pre-contact warning. These results do not establish reliable early warning in new CCTV footage.

| Recording | Contact (s) | First console warning (s) | Lead (s) |
|---|---:|---:|---:|
| 025 | 31.44 | 30.02 | 1.42 |
| 010 | 21.00 | 19.79 | 1.21 |
| 005 | 14.76 | 13.24 | 1.52 |
| 023 | 18.10 | 15.55 | 2.55 |

## Measurement

The player analyses a local recording at playback speed. It scores each primary proposal with the fold's expanded ridge head using the current and up to seven preceding visual embeddings. Positive margins enter the existing two-view confirmation policy. A rejection leaves the stream running. The first confirmed event prints a review warning and ends analysis. The player receives no contact metadata. The separate evaluator stops consumption at the first tick reaching contact if no earlier alarm ends playback.

The clock starts after model loading and file checks and includes decoding, inference and the flushed console warning. Windows sound was disabled. Speaker latency, live camera and dashboard delivery remain untested.

The evaluator checked 26 source hashes, published contact frames, frame rates and fold membership. It ran CPU playback on all ten recordings with an upstream pre-contact proposal. For 16 silent recordings it verified archived paced upstream traces through contact. The filter cannot add a warning without an upstream proposal. All ten proposal scores matched offline results exactly. The saved traces include rejected proposals. See [delivery results](outputs/normal_sections_20261225/contrast/delivery/results.csv) and [score parity](outputs/normal_sections_20261225/contrast/delivery/parity.csv).

## Limits

Three premature first alerts led contact by 18.14, 36.02 and 6.11 seconds. These are separate from the earlier [weak control study](NORMAL_CONTRAST_20261225.md) on 68 recordings (1.338 hours reused per fold). Its offline mean was 1.64 alarms/h and worst fold 2.99/h. This run did not remeasure control rates. A 200 ms shift previously reduced timely detections to 2/26. The largest bottleneck is the 16 silent sources. Investigate missed proposals across sampling offsets before tuning the final filter. Validate on independent sources before deployment.

## Run from components/c3_aggression_detection in PowerShell

The demo is a selected example. Add --sound to request a Windows notification. The evaluator reuses completed receipts. The standalone command creates a fresh timestamped output directory.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.contrast_player --fold 0 --video outputs/first_contact_full_v1/redid/pos_025_small.avi
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.contrast_delivery
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.contrast_parity
```

325 targeted tests passed.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_posture_bag.py','tests/test_pair_path.py','tests/test_normal_contrast.py','tests/test_contrast_player.py','tests/test_omission_trial.py','tests/test_common_controls.py','tests/test_phase_controls.py','tests/test_phase_check.py','tests/test_phase_player.py','tests/test_reference_guard.py','tests/test_rgb_rescue.py','tests/test_rgb_rescue_gate.py','tests/test_vsd_rank.py','tests/test_xd_fixed_pair.py','tests/test_xd_sound_trial.py','tests/test_scene_surprise.py','tests/test_local_contrast_flow.py','tests/test_alarm_evidence.py','tests/test_c3_alarm_study.py','tests/test_ucf_fixed_transfer.py','tests/test_pair_rank.py','tests/test_pair_persistence.py','tests/test_restart_diagnostics.py','tests/test_restart_challenge.py','tests/test_v1_delivery_pair.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```
