# Does unexpected visual change predict the first fight frame?

**Keep the existing experimental player.** The forecast branch caught one recording in time (025), already covered by the existing system. Combining their alerts added three premature first warnings and no timely warnings.

## CPU experiment

We reused the published Re-DID first fight frames, cached visual embeddings, five source folds and 68 weak normal controls totalling 4,817.05 unique seconds. No new human annotations or locked test data entered training or calibration. This is repeated exploratory development. Published action starts are proxies for physical contact. No independent warning or deployment claim follows.

On each fold a ridge regression learned to forecast the next embedding change from the previous two changes on training normals, with equal total weight per source. The classifier sees the current prediction error and its two-step sum. A matched ablation uses raw changes. Each head ranks 16 training recordings' warning segments (1.2–3.2 seconds before onset) above their own earlier history (>4.2 seconds) and difficult normal samples. Two consecutive scores must exceed the maximum confirmed training/development normal score. Scene boundaries and gaps over 0.6 seconds reset history. Evaluation uses frame time and the first alarm, with five seconds between alarms.

| Policy | Timely 1–3 s | Early | Late | Silent | Assigned alarms/h | Mean/h | Worst/h |
|---|---:|---:|---:|---:|---:|---:|---:|
| Existing experimental guard | 5/26 | 3 | 0 | 18 | 0.75 | 1.79 | 2.99 |
| Raw changes | 1/26 | 5 | 1 | 19 | 8.97 | 9.72 | 29.15 |
| Forecast errors | 1/26 | 5 | 1 | 19 | 6.73 | 10.31 | 38.11 |
| Existing plus forecast | 5/26 | 6 | 0 | 15 | 7.47 | 11.66 | 38.86 |

Assigned rates use one model per control. The mean and worst rate reuse the same controls across five folds. Control alarms approximate false alarms. They are not individually adjudicated.

## Failure analysis

- The initial hard maximum left three of ten ranking vectors exactly zero. A smooth normal rival (log mean exponential with scale 10) yielded ten nonzero vectors. The final run rejects a collapsed head. Original pilot files remain in outputs/change_residual_20261226.
- All 26 fights had eligible samples. In 25 with earlier comparisons, a warning sample outranked an earlier one about 48.0% of the time for forecast errors and 48.2% for raw changes. Lowering the threshold cannot repair that ordering.
- Fold 2 generated 51 of 69 forecast control alarms. Across the five runs, 21 controls triggered and n_158_0_0_1_0 accounted for 21 alarms. Excluding difficult controls would bias the evaluation.
- A future study should measure whether relative motion between two tracked people adds information beyond scene-wide changes. Keep control recordings out of model selection.

## Verification

The second CPU run reproduced the saved tensors, threshold values and event files. The targeted suite passed 383 tests. Outputs are in outputs/change_smooth_20261226. From the component directory with the existing caches and prior replay files available, run

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.change_trial
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_posture_bag.py','tests/test_pair_path.py','tests/test_normal_contrast.py','tests/test_contrast_player.py','tests/test_transition_rescue.py','tests/test_motion_tiles.py','tests/test_motion_recurrence.py','tests/test_single_pass_player.py','tests/test_long_motion_controls.py','tests/test_shifted_recurrence.py','tests/test_paired_tiles.py','tests/test_participant_map.py','tests/test_change_residual.py','tests/test_omission_trial.py','tests/test_common_controls.py','tests/test_phase_controls.py','tests/test_phase_check.py','tests/test_phase_player.py','tests/test_reference_guard.py','tests/test_rgb_rescue.py','tests/test_rgb_rescue_gate.py','tests/test_vsd_rank.py','tests/test_xd_fixed_pair.py','tests/test_xd_sound_trial.py','tests/test_scene_surprise.py','tests/test_local_contrast_flow.py','tests/test_alarm_evidence.py','tests/test_c3_alarm_study.py','tests/test_ucf_fixed_transfer.py','tests/test_pair_rank.py','tests/test_pair_persistence.py','tests/test_restart_diagnostics.py','tests/test_restart_challenge.py','tests/test_v1_delivery_pair.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```
