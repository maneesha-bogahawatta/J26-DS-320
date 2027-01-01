# Can learning where the participants are improve warning time?

Keep the existing experimental player. Training with published participant boxes improved localisation relative to the same network without box targets. Neither new network produced a timely first warning by itself. A centre crop covered more pairs but lost one timely warning when used with the frozen temporal classifier.

## Design

Each decision uses three consecutive valid motion observations from one shot. A convolutional network scores 44 overlapping 240 × 240 regions on a 640 × 360 grid. The alarm score averages the three highest logits after reflection averaging and ensembling. We trained two variants with the same ranking objective, five recording folds and seeds 7, 17 and 27 on CPU. Warning bags span 1.2–3.2 seconds before the published fight frame. Earlier samples over 4.2 seconds away and normal clips supply negatives. The threshold is the maximum development normal score per ensemble.

For the auxiliary loss only, the first published fight action identifies the two people. Available training boxes 1–3 seconds earlier reward regions covering both. A single box receives half weight. Absent annotations receive no spatial supervision. No participant ID, box or contact time enters the scoring network. Held box coverage is calculated after saving predictions. No new manual labels or locked test recordings were used.

## First warnings

26 Re-DID development fights and 68 weak controls (4,817.05 unique seconds). Timely means the first warning falls 1–3 seconds before the published start using frame time. Assigned rates use one fold per control. Mean rates average five runs over the same footage. Control alarms are a proxy for false alarms. Five-second cooldown.

| Policy | Timely | Too early | Silent | Assigned/h | Mean/h |
|---|---:|---:|---:|---:|---:|
| Existing contrast and motion guard | 5 | 3 | 18 | 0.75 | 1.79 |
| Motion map without boxes | 0 | 13 | 13 | 51.57 | 40.95 |
| Motion map with box supervision | 0 | 6 | 20 | 12.70 | 8.22 |
| Contrast and supervised map | 3 | 8 | 15 | 13.45 | 9.86 |
| Existing policy with centre crop | 4 | 3 | 19 | 1.49 | 1.79 |
| Existing warnings plus centre branch | 5 | 3 | 18 | 1.49 | 1.94 |

No late pre-contact first warnings in these rows. The existing policy replay matched all archived alarm lists. Its worst fold still reached 2.99/h. The centre comparison is exploratory and was motivated by the box audit. It reuses the frozen motion model and thresholds.

## What failed

A hit covers at least half of every available participant box in the highest-scoring region.

| Region | Both boxes, 7 recordings | Single box, 17 recordings |
|---|---:|---:|
| Unassisted | 6/27 | 26/66 |
| Participant supervision | 10/27 | 34/66 |
| Existing motion crop | 10/27 | 17/66 |
| Centre | 16/27 | 46/66 |

On 24 eligible recordings the mean within-recording probability of ranking a warning-window sample above an earlier sample fell from 0.508 to 0.465 with supervision (ties half credit). Better coverage alone did not establish when an interaction would escalate. The next experiment should separate temporal ranking within each recording from spatial supervision and compare against a fixed centre control. Repeated development use and sparse boxes limit generalisation. Published fight starts do not independently verify early cues or exact physical contact.

## Reproduce from the component directory in PowerShell

Requires existing flow caches, publisher archives, source folds and frozen motion and contrast artifacts. Results are under outputs/participant_map_20261226. The targeted regression suite passed 378 tests, including six new checks.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.participant_fit
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.participant_trial
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.participant_crop
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_posture_bag.py','tests/test_pair_path.py','tests/test_normal_contrast.py','tests/test_contrast_player.py','tests/test_transition_rescue.py','tests/test_motion_tiles.py','tests/test_motion_recurrence.py','tests/test_single_pass_player.py','tests/test_long_motion_controls.py','tests/test_shifted_recurrence.py','tests/test_paired_tiles.py','tests/test_participant_map.py','tests/test_omission_trial.py','tests/test_common_controls.py','tests/test_phase_controls.py','tests/test_phase_check.py','tests/test_phase_player.py','tests/test_reference_guard.py','tests/test_rgb_rescue.py','tests/test_rgb_rescue_gate.py','tests/test_vsd_rank.py','tests/test_xd_fixed_pair.py','tests/test_xd_sound_trial.py','tests/test_scene_surprise.py','tests/test_local_contrast_flow.py','tests/test_alarm_evidence.py','tests/test_c3_alarm_study.py','tests/test_ucf_fixed_transfer.py','tests/test_pair_rank.py','tests/test_pair_persistence.py','tests/test_restart_diagnostics.py','tests/test_restart_challenge.py','tests/test_v1_delivery_pair.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```
