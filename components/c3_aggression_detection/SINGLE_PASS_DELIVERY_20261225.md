# Single-decoder CPU replay

**5 of 26 first warnings arrived 1–3 seconds before published contact (19.23%).** Three came prematurely and 18 recordings had no pre-contact alert. The earlier two-decoder run delivered 4/26. The additional timely delivery came from recording 010. Its decision frame was unchanged at 19.6 s. The combined console decision moved from 1.08 s after contact to 1.19 s before contact.

## Engineering change

The player shares one paced frame stream between the contrast and local-motion branches. It starts encoding the 200 ms lookback after that frame arrives. At each decision it checks the exact index before updating temporal state. A scheduling miss recomputes the required past frame. It uses the frozen recurrence weights, rules and thresholds. The dashboard and default model remain unchanged.

## Paired development trial

One replay per recording using the existing five source-held folds. The evaluator stops after the first alert or the first tick at or beyond contact. Timing starts after model and file checks and includes combined computation and console output. Sound was disabled. This experiment covers local recorded video. Camera capture, network and speaker delays remain unmeasured.

| Timing measure | Earlier player | Single decoder |
|---|---:|---:|
| First warnings delivered within target | 4/26 | 5/26 |
| Median delay from frame to completed decision | 240 ms | 211 ms |
| 95th percentile delay | 10.71 s | 2.04 s |
| Worst delay | 16.07 s | 3.44 s |
| Decisions over 400 ms behind | 340/2,124 | 280/2,124 |

[Per-recording results](outputs/motion_tiles_20261225/recurrence/single_pass/results.csv) · [Paired timings](outputs/motion_tiles_20261225/recurrence/single_pass/timing.csv) · [Aggregate](outputs/motion_tiles_20261225/recurrence/single_pass/timing.json)

All 2,124 trace rows matched on all previously recorded fields except elapsed time. All 2,098 decisions after the initial frames used the correct precomputed offset. Per-recording 95th percentile delay decreased on 16/26 videos. System load was uncontrolled in these separate runs. One additional success does not establish a repeatable improvement.

| Recording | Branch | Lead in seconds |
|---|---|---:|
| 025 | Contrast | 1.66 |
| 010 | Contrast | 1.19 |
| 005 | Contrast | 1.69 |
| 021 | Motion | 1.98 |
| 023 | Contrast | 2.53 |

The [archived V1 trial](V1_PAIRED_DELIVERY_20261224.md) delivered 2/26 on these sources. The [recurrence control replay](MOTION_RECURRENCE_20261225.md) averaged 1.79 alarms/h across five models on 68 weak controls, with a worst fold of 2.99/h. Those are cached control results. This experiment did not measure a new false-alarm rate. Repeated exploration on the same positives limits generalisation. Priorities are longer source-separated negative footage, fresh independently timed fights and latency under sustained load. No deployment claim.

## PowerShell from Component 03

The selected example uses fold 2 and supports optional --sound. The study command audits existing receipts on repeat invocation. 353 targeted tests passed.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.single_pass_player --fold 2 --video outputs/first_contact_full_v1/redid/pos_021_small.avi
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.single_pass_delivery
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.single_pass_timing
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_posture_bag.py','tests/test_pair_path.py','tests/test_normal_contrast.py','tests/test_contrast_player.py','tests/test_transition_rescue.py','tests/test_motion_tiles.py','tests/test_motion_recurrence.py','tests/test_single_pass_player.py','tests/test_omission_trial.py','tests/test_common_controls.py','tests/test_phase_controls.py','tests/test_phase_check.py','tests/test_phase_player.py','tests/test_reference_guard.py','tests/test_rgb_rescue.py','tests/test_rgb_rescue_gate.py','tests/test_vsd_rank.py','tests/test_xd_fixed_pair.py','tests/test_xd_sound_trial.py','tests/test_scene_surprise.py','tests/test_local_contrast_flow.py','tests/test_alarm_evidence.py','tests/test_c3_alarm_study.py','tests/test_ucf_fixed_transfer.py','tests/test_pair_rank.py','tests/test_pair_persistence.py','tests/test_restart_diagnostics.py','tests/test_restart_challenge.py','tests/test_v1_delivery_pair.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```
