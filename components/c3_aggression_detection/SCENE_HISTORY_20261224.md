# Does a recent camera baseline help early warnings?

**Decision.** Keep the previous selective-confirmation demo. A short warm-up recovered a UCF anomaly warning, but the new motion branch produced too many false alarms. The default checkpoint and dashboard were unchanged.

## CPU delivery on UCF-Crime

[Timely replay, 047](outputs/field_20261223/focused/scene_history/paced/Fighting047_x264.html) · [Premature replay, 003](outputs/field_20261223/focused/scene_history/paced/Fighting003_x264.html) · [All four traces](outputs/field_20261223/focused/scene_history/paced/summary.csv)

UCF-Crime marks anomaly segment starts. These boundaries do not verify first physical contact. We selected the warm-up variant for a paced replay after viewing offline results. This makes the four-recording exercise exploratory. No UCF fitting or new manual labels were used. A separate evaluator stopped each replay at the first alarm or the first decision at or beyond the published boundary. The model had no access to that boundary. All four pre-boundary first alarm outcomes agreed with cached results.

| Recording | Segment start | First console warning | Outcome |
|---|---:|---:|---|
| Fighting003 | 60.667 s | 44.541 s | 16.125 s early |
| Fighting033 | 19.000 s | None | Miss |
| Fighting042 | 9.667 s | None | Miss |
| Fighting047 | 6.667 s | 4.137 s | 2.530 s lead |

The ungated motion branch first warned at 1.2 s on 047. Warm-up suppressed that trigger, leaving the system able to issue a new warning at the 4.0 s frame. The console delay was 137 ms. On 033 warm-up removed the early warning and produced no replacement. V1 and selective confirmation had 0/4 timely first warnings using frame time in the [previous transfer test](FIRST_WARNING_EVIDENCE_20261224.md).

## Protocol and results

All policies use the same [frozen motion heads](LOCAL_CONTRAST_FLOW_20261224.md). A 12-second history keeps only available scores from the same scene. A cut or a decision gap over 650 ms clears it. The newest second is excluded from the reference.

- Warm-up requires five available reference scores before the original threshold may emit an alarm.
- Adaptive also requires exceeding the previous maximum and the median plus four scaled median absolute deviations.
- Persistent requires two consecutive adaptive decisions. Missing scores interrupt confirmation.

Each variant applies its own five-second cooldown after acceptance. The Re-DID study uses the same five source folds and the first delivered warning under a simulated 200 ms delay. Zero-delay hit counts agreed. UCF-Crime uses fixed fold zero and the frame clock. False alarms count all emitted alerts during 4,817.05 s of mixed controls and 768.27 s of UCF controls, respectively.

| Motion policy | Re-DID timely | Mixed alarms/h | UCF timely | UCF alarms/h |
|---|---:|---:|---:|---:|
| Ungated | 3/26 | 22.42 | 0/4 | 46.86 |
| Warm-up | 3/26 | 19.43 | 1/4 | 28.12 |
| Adaptive | 2/26 | 12.70 | 0/4 | 18.74 |
| Persistent | 0/26 | 0.75 | 0/4 | 0 |

Warm-up reduced Re-DID target coverage from 69 to 57 ticks and from 19 to 17 recordings. On the 68 controls, 8,570 of 9,130 previously usable ticks remained. On UCF 19/19 usable target ticks remained, and 1,178 of 1,302 usable normal ticks remained. The six false alarms on 20 UCF controls occurred in just 12.8 minutes.

Combining adaptive motion and selective confirmation preserved 6/26 timely first warnings while reducing the previous combination's 31 control alarms to 19 (14.20/h). Selective alone gave 5/26 with 3 alarms (2.24/h). The extra hit is too expensive. The low alarm rate under persistence coincides with a loss of every timely motion warning.

[Full development results](outputs/field_20261223/focused/scene_history/summary.csv) · [UCF results](outputs/field_20261223/focused/scene_history/ucf.csv)

## Reproduction

From Component 03 in PowerShell with the previous motion caches and raw UCF recordings available. The paced command validates and reuses archived traces when present. Replays include local video frames. Keep them local.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.scene_surprise
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.scene_delivery
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.scene_replay
node tests/check_alarm_replay.cjs outputs/field_20261223/focused/scene_history/paced/Fighting047_x264.html
node tests/check_alarm_replay.cjs outputs/field_20261223/focused/scene_history/paced/Fighting003_x264.html
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_posture_bag.py','tests/test_scene_surprise.py','tests/test_local_contrast_flow.py','tests/test_alarm_evidence.py','tests/test_c3_alarm_study.py','tests/test_ucf_fixed_transfer.py','tests/test_pair_rank.py','tests/test_pair_persistence.py','tests/test_restart_diagnostics.py','tests/test_restart_challenge.py','tests/test_v1_delivery_pair.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```

267 targeted Python tests passed. The exported player logic passed the Node checks on 201 and 609 frames respectively. Browser rendering and physical sound were not tested.
