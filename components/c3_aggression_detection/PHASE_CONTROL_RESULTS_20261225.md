# Does a second sampling schedule improve first warnings?

**Decision** — Keep the experimental player unchanged. Accepting the earliest alarm from two schedules gave no additional timely first warnings, two more premature warnings and one more control alarm than the original delayed policy.

| Frame-clock policy | Timely first alert | Premature | Control alarms | Alarms/hour | One-sided 95% upper rate* |
|---|---:|---:|---:|---:|---:|
| Archived V1 | 1/26 (3.85%) | — | 1 | 0.747 | — |
| Delayed, original start | 6/26 (23.08%) | 4 | 3 | 2.242 | 5.795 |
| Delayed, 200 ms later start | 3/26 (11.54%) | 5 | 2 | 1.495 | 4.705 |
| Earliest of both | 6/26 (23.08%) | 6 | 4 | 2.989 | 6.841 |

*Illustrative exact Poisson limit under a constant independent event rate. These heterogeneous mixed controls may violate that assumption. The observed original rate only narrowly meets the 2.29/hour target. The evidence cannot establish a population rate below that target.

## What was measured

Prior [Re-DID frame replay](PHASE_CONFIRMATION_20261225.md) and [V1 comparison](V1_PAIRED_DELIVERY_20261224.md) were matched by recording. No first warning was replaced by a later correct one. Original delayed versus V1 had six timely wins and one loss across the same 26 sources. The nominal two-sided sign test gives 0.125. Repeated experimentation, including design after inspecting recording 003, precludes a confirmatory interpretation. The two schedules are paired observations of the same videos. Only three recordings met the 1–3 s window under both schedules.

New CPU replay used the same 68 control intervals totalling 4,817.05 seconds (1.338 h) and the original fold checkpoints. The shifted primary stream starts 200 ms into each interval, follows 15 Hz sampling and uses 400 ms decisions. It produced 12,041 decision ticks, 13 actor signals and one forecast-watch signal. For each possible proposal the replay computes person evidence from the bounded history and the next decision if needed for crowd confirmation. Where a primary proposal exists, the earlier RGB branch runs on the full observation stream. This uses only available signals for each decision. The sparse implementation matched all 13 original proposals across 14,324 cached ticks on 94 sources. These are offline frame-clock results. No new real-time throughput claim is made.

All shifted primary alarms were supported immediately. Control n_379_0_0_1_0 warned at 8.0 and 8.2 seconds. Control n_620_1_0_1_0 warned only on the shifted grid at 685.8 seconds. Two original alarms were absent on the shifted grid. The joint replay takes either alarm in chronological order using a shared five-second cooldown. It never chooses a phase based on the reference label. It is a replay calculation, not a new deployed model.

## Decode sensitivity

A single-threaded OpenCV pass associated a decoder diagnostic with n_379_0_0_1_0. A separate PyAV pass decoded all 5,760 frames without a flagged corrupt frame and an isolated OpenCV repeat did not reproduce the message. The cause and impact are uncertain. Keeping this source in the primary analysis avoids removing a control that triggered. Excluding its full 192 seconds leaves 4,625.05 seconds and rates of 1.557, 0.778 and 2.335/h respectively. The joint rate still exceeds the target.

## Evidence and reproduction

[Paired outcomes](outputs/phase_controls_20261225/first.csv) · [Comparison](outputs/phase_controls_20261225/both.csv) · [All control traces and counts](outputs/phase_controls_20261225/alarms/events.json) · [Sensitivity analysis](outputs/phase_controls_20261225/decode.json)

Run from the component directory with the existing local models, data and upstream results. Completed feature and gate traces are reused. The decoder check is environment-dependent. No locked test clips or new reviewer labels were used.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.phase_controls
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.phase_control_gate
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.phase_sparse_check
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.phase_union_audit
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.phase_decode_check
```

309 targeted tests passed. New checks cover 25/30 fps interval alignment, sparse context, cooldown and paired statistics.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_posture_bag.py','tests/test_pair_path.py','tests/test_phase_controls.py','tests/test_phase_check.py','tests/test_phase_player.py','tests/test_reference_guard.py','tests/test_rgb_rescue.py','tests/test_rgb_rescue_gate.py','tests/test_vsd_rank.py','tests/test_xd_fixed_pair.py','tests/test_xd_sound_trial.py','tests/test_scene_surprise.py','tests/test_local_contrast_flow.py','tests/test_alarm_evidence.py','tests/test_c3_alarm_study.py','tests/test_ucf_fixed_transfer.py','tests/test_pair_rank.py','tests/test_pair_persistence.py','tests/test_restart_diagnostics.py','tests/test_restart_challenge.py','tests/test_v1_delivery_pair.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```
