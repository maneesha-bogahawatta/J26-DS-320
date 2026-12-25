# Can paired training stabilise early warnings?

The two training variants did not improve the primary endpoint. Only recordings 005 and 023 received a timely first warning under both sampling schedules. Keep the current experimental player unchanged.

| Combined policy | Original timely | Shifted timely | Timely on both | Control alarms/h, original / shifted |
|---|---:|---:|---:|---:|
| Existing recurrence | 5/26 | 2/26 | 2/26 | 0.75 / 1.49 |
| Paired augmentation | 4/26 | 2/26 | 2/26 | 0.75 / 1.49 |
| Paired consistency | 4/26 | 2/26 | 2/26 | 0.75 / 0.75 |

Each control rate uses one assigned fold per recording, 68 weak controls and 4,817.05 seconds. The shift is 200 ms. Counting begins at the first alarm, with a five-second cooldown. One control alarm changes the rate by 0.75/h. These are frame times on repeatedly studied development recordings. Playback latency and performance on independent fights remain unverified for the new models.

## Experiment

Rebuilt motion crops for 126 source recordings. Checked video digests, locked test exclusion and agreement with the previously observed shifted timestamps. The decoder again reported a damaged H.264 block. All expected evaluation samples were accounted for. The earlier decoder audit flagged n_379, which remains in the primary analysis.

Two CNN variants × five source-held folds × three seeds gave 30 CPU fits. All views of a recording stay in its partition. Matched samples are within 250 ms and use only past motion at each endpoint. Both samples must fall 1.2–3.2 s before published contact for the positive training bag. Earlier negatives have over 4.2 s lead. No new manual annotations were used.

Augmentation ranks positive and negative bags within each schedule. Consistency training ranks the weaker positive peak against the stronger negative peak across schedules, with an extra loss for disagreement. Inference uses one schedule at a time. Both variants use the maximum normal score across development negatives on both schedules and extra training sections. This calibration differs from the original model, so the two new variants are the matched comparison. The existing contrast branch, temporal checks and recurrence filter were preserved.

[Stage results](outputs/paired_tiles_20261226/fit/trial/summary.csv) · [Events](outputs/paired_tiles_20261226/fit/trial/events.json) · [Training plan](outputs/paired_tiles_20261226/fit/plan.json)

## Where the signal failed

Neither new motion model alone produced a timely first warning on either schedule, even before temporal filtering. Recording 021 lost its original timely warning. The two stable hits came from the unchanged contrast branch.

The [within-recording score audit](outputs/paired_tiles_20261226/fit/trial/gap.csv) compares each pre-contact training-window score against earlier scores in the same recording, with half credit for ties. Each eligible recording has equal weight. For consistency training the mean was 0.576 / 0.604 on 77 eligible training-fold appearances and 0.476 / 0.469 on 24 eligible held-out recordings. Two held recordings lacked a usable comparison. The held-out ranks are near chance and give little support for threshold adjustment alone.

Next test whether the automatically chosen motion region actually follows the interacting pair over time. Use existing publisher boxes for a training-only localisation objective and a separate held-out diagnostic. Keep deployment inputs independent of annotation files.

## PowerShell from Component 03

372 targeted tests passed. Existing caches and models remain intact.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.paired_tile_cache
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.paired_tile_fit
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.paired_tile_trial
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.paired_tile_gap
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_posture_bag.py','tests/test_pair_path.py','tests/test_normal_contrast.py','tests/test_contrast_player.py','tests/test_transition_rescue.py','tests/test_motion_tiles.py','tests/test_motion_recurrence.py','tests/test_single_pass_player.py','tests/test_long_motion_controls.py','tests/test_shifted_recurrence.py','tests/test_paired_tiles.py','tests/test_omission_trial.py','tests/test_common_controls.py','tests/test_phase_controls.py','tests/test_phase_check.py','tests/test_phase_player.py','tests/test_reference_guard.py','tests/test_rgb_rescue.py','tests/test_rgb_rescue_gate.py','tests/test_vsd_rank.py','tests/test_xd_fixed_pair.py','tests/test_xd_sound_trial.py','tests/test_scene_surprise.py','tests/test_local_contrast_flow.py','tests/test_alarm_evidence.py','tests/test_c3_alarm_study.py','tests/test_ucf_fixed_transfer.py','tests/test_pair_rank.py','tests/test_pair_persistence.py','tests/test_restart_diagnostics.py','tests/test_restart_challenge.py','tests/test_v1_delivery_pair.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```
