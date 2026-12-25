# How stable are first warnings when sampling starts later?

**Only 2 of 26 fights had a timely first warning under both schedules.** Moving the first decision from zero to the first available 15 Hz sample at or after 200 ms reduced frame-time recall from 19.23% to 7.69%. This changes the inputs. A constant 200 ms delivery delay applied to the original decisions preserved all five timely outcomes. The warning system is sensitive to which frames it observes.

| Policy | Timely | Premature | Late | Silent | Control alarms | Alarms/h |
|---|---:|---:|---:|---:|---:|---:|
| Original | 5 | 3 | 0 | 18 | 1 | 0.75 |
| Shifted | 2 | 3 | 1 | 20 | 2 | 1.49 |
| Earliest of either | 5 | 5 | 0 | 16 | 3 | 2.24 |
| Agreement within 1 second | 2 | 1 | 1 | 22 | 0 | 0 |

## Protocol

The CPU experiment used the same held-out recording folds and frozen contrast, motion and recurrence rules. All 26 Re-DID recordings were decoded again through the pre-contact interval, including after rejected proposals. The evaluator compared each first upstream proposal with the original shifted trace. The 68 weak controls used their assigned checkpoint, previously computed shifted contrast proposals and freshly decoded motion evidence. The audit checked 2,263 positive and 12,041 control decision ticks. One assigned fold per control over 4,817.05 seconds is distinct from the earlier all-fold average. This is a development replay with frame timestamps, without a new real-time delivery measurement. No new manual annotations or locked test data were used.

The earliest policy merges alarms with a five-second cooldown. Agreement is an exploratory sensitivity check and records the later time. Neither policy picks a clock using the answer. All variants count only the first warning for each fight. [Per-recording leads](outputs/motion_tiles_20261225/recurrence/half_tick/leads.csv) · [Policy and latency results](outputs/motion_tiles_20261225/recurrence/half_tick/latency.csv) · [Trace audit](outputs/motion_tiles_20261225/recurrence/half_tick/audit.json).

## Findings

- Both schedules caught 005 and 023. Recording 010 moved from 1.4 to 0.8 seconds before contact. Recordings 025 and 021 went silent.
- On 021, the original local-motion score of 2.488 narrowly exceeded the 2.438 cutoff. The shifted peak in the warning interval was about 0.71. The score fell below threshold before recurrence filtering. Lowering a cutoff for this example would bias the evaluation.
- Accepting either clock introduced premature warnings on 008 and 009. The result does not justify replacing the original player.
- The decoder emitted an H.264 error. All scheduled samples were returned, but image integrity cannot be assumed. The [earlier decoder audit](outputs/phase_controls_20261225/decode.json) flagged n_379_0_0_1_0. Retaining it is the primary analysis. Excluding its 192 s and one shifted alarm gives 0.78/h original, 0.78/h shifted and 1.56/h earliest on 4,625.05 seconds.

A next experiment should train on multiple sampling offsets within each training source, enforce consistency on aligned time windows and retain a single online inference path. Hold out entire source families, including every offset. Report worst-offset recall and control rate before choosing a deployment model. Independent validation remains outstanding.

## Reproduction from Component 03

The replay reuses completed traces. 365 targeted tests passed.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.shifted_recurrence
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.half_tick_audit
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_posture_bag.py','tests/test_pair_path.py','tests/test_normal_contrast.py','tests/test_contrast_player.py','tests/test_transition_rescue.py','tests/test_motion_tiles.py','tests/test_motion_recurrence.py','tests/test_single_pass_player.py','tests/test_long_motion_controls.py','tests/test_shifted_recurrence.py','tests/test_omission_trial.py','tests/test_common_controls.py','tests/test_phase_controls.py','tests/test_phase_check.py','tests/test_phase_player.py','tests/test_reference_guard.py','tests/test_rgb_rescue.py','tests/test_rgb_rescue_gate.py','tests/test_vsd_rank.py','tests/test_xd_fixed_pair.py','tests/test_xd_sound_trial.py','tests/test_scene_surprise.py','tests/test_local_contrast_flow.py','tests/test_alarm_evidence.py','tests/test_c3_alarm_study.py','tests/test_ucf_fixed_transfer.py','tests/test_pair_rank.py','tests/test_pair_persistence.py','tests/test_restart_diagnostics.py','tests/test_restart_challenge.py','tests/test_v1_delivery_pair.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```
