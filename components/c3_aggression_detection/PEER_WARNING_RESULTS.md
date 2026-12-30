# Can other fights teach the model when to warn?

**The primary model did not improve first-warning recall.** A secondary filter kept five timely first warnings and removed two control alarms across five runs. That difference did not replicate when sampling began 200 ms later. Keep the existing experimental player.

## Experiment

Each training fight contributes a prototype of CLIP changes 1–3 s before the published contact boundary, relative to its own earlier changes. Each observation is compared with prototypes on three time scales. The model sees mean, top-three mean and spread of similarities, plus differences from a past-only reference in the same shot. A learned linear score must persist for two ticks. The alarm cutoff is the maximum confirmed normal score across training, expanded training sections and development. Cooldown is five seconds.

Five source-separated folds each used 16 or 17 training fights and 24 training controls. The primary training comparison excluded each fight's own prototype when computing its training features. Its target peak must outrank both normal recording peaks and its strongest earlier score. One comparison dropped the earlier-score penalty. Another included the training example's own prototype. All three exclude held recordings from the prototype bank, training and threshold fitting. No new annotations.

[Model results](outputs/peer_warning_v1/results.json) use 26 previously studied Re-DID recordings and 68 weak controls (4,817.05 unique seconds). Mean alarms/h average five runs on those same controls. The first video-time warning must fall 1–3 seconds before contact. Rank is the mean fraction of target versus earlier score pairs ordered correctly, ties half-weighted, on 25 comparable fights.

| Policy | Timely /26 | Premature | Mean alarms/h | Rank | Target peak beats earlier peak |
|---|---:|---:|---:|---:|---:|
| Archived V1 | 1 | 8 | 0.75 | — | — |
| Existing player | 5 | 3 | 1.79 | — | — |
| Normal rivals only | 0 | 7 | 6.28 | 41.71% | 1/25 |
| Primary, also penalize earlier peaks | 0 | 8 | 4.63 | 45.26% | 1/25 |
| Allow own training prototype | 0 | 4 | 4.04 | 55.57% | 4/25 |

All three new models stayed silent on the three previously evaluated [UCF event proxies](VA30_ALIGNMENT_RESULTS.md) using fold zero. Those timestamps cannot verify first contact. Adding the primary alarms to the player kept five timely first warnings but increased premature warnings from three to ten.

## Follow-up filter

The exploratory filter can reject existing warnings after cooldown. It cannot generate or retime warnings. Each fold used the source-balanced tenth percentile of available development target scores. Missing scores abstain. Four development fights per fold supplied the thresholds.

| Policy | Timely /26 | Premature | Mean alarms/h | Assigned alarms/h | Worst fold/h |
|---|---:|---:|---:|---:|---:|
| Existing player | 5 | 3 | 1.79 | 0.75 | 2.99 |
| Normal rivals only | 4 | 3 | 1.49 | 0.00 | 2.99 |
| Primary | 3 | 3 | 1.64 | 0.75 | 2.99 |
| Allow own training prototype | 5 | 3 | 1.49 | 0.75 | 2.99 |

The last comparison removed one dancing alarm and one alarm from a sequence flagged for a decoding issue. Leaving that sequence out changes mean alarms/h from 0.93 to 0.78. The full-sample difference has a paired 95% bootstrap range of −0.81 to 0.00 alarms/h across 10,000 control-recording resamples, grouping repeated fold predictions. The assigned rate counts each control once. The worst fold still exceeds 2.29/h.

Starting 200 ms later, the existing player and that comparison both produced 2/26 timely warnings and 1.49 assigned alarms/h. This was a sensitivity check with cached proposals and newly encoded recent frames. All 60 original proposal/model decisions matched using at most 24 recent samples. These checks do not measure real-time latency or show reliable gains on new footage.

[Filter](outputs/peer_warning_v1/filter/report.json) · [Per-alarm evidence](outputs/peer_warning_v1/filter/points.csv) · [Shifted results](outputs/peer_warning_v1/filter/offset/report.json) · [Bounded replay and uncertainty](outputs/peer_warning_v1/filter/recount.json)

## Reproduce in Component 03

Requires the existing local CPU runtime, CLIP caches, video files, fold assignments and prior event traces. The targeted suite passed 441 tests. The replay audit was run separately.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.peer_trial
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.peer_filter
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.peer_offset
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.peer_recount
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_posture_bag.py','tests/test_pair_path.py','tests/test_normal_contrast.py','tests/test_contrast_player.py','tests/test_transition_rescue.py','tests/test_motion_tiles.py','tests/test_motion_recurrence.py','tests/test_single_pass_player.py','tests/test_long_motion_controls.py','tests/test_shifted_recurrence.py','tests/test_paired_tiles.py','tests/test_participant_map.py','tests/test_change_residual.py','tests/test_articulation.py','tests/test_ut_player.py','tests/test_pose_resolution.py','tests/test_solo_pose.py','tests/test_omission_trial.py','tests/test_common_controls.py','tests/test_phase_controls.py','tests/test_phase_check.py','tests/test_phase_player.py','tests/test_reference_guard.py','tests/test_rgb_rescue.py','tests/test_rgb_rescue_gate.py','tests/test_vsd_rank.py','tests/test_xd_fixed_pair.py','tests/test_xd_sound_trial.py','tests/test_scene_surprise.py','tests/test_local_contrast_flow.py','tests/test_alarm_evidence.py','tests/test_c3_alarm_study.py','tests/test_ucf_fixed_transfer.py','tests/test_pair_rank.py','tests/test_pair_persistence.py','tests/test_restart_diagnostics.py','tests/test_restart_challenge.py','tests/test_v1_delivery_pair.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py','tests/test_full_warning_intervention.py','tests/test_caption_bridge.py','tests/test_uca_transport.py','tests/test_uca_motion_witness.py','tests/test_dyad_area.py','tests/test_flow_area.py','tests/test_va30_alignment.py','tests/test_consensus_trial.py','tests/test_peer_warning.py']))"
```
