# Does correcting fight-onset timing improve advance warning?

**Keep the experimental player.** The timing intervention reduced normal-control alarms. Neither UBI-only model warned in time on any development fight. The ranking change was also common with arbitrary earlier labels.

## Matched timing experiment

The [VA30 correction list](https://github.com/nathangamache/violence_anticipation/tree/master/benchmark/labels_v3) contained 34 first-event reviews matching locally locked UBI training IDs. Eleven unclear and 15 no-violence decisions were excluded. Of the remaining eight, one onset moved to 1 s, too short for the complete lead window. The other seven recordings came from seven leakage groups. Four timings were retained and three changed.

| UBI ID | Original (s) | AI review (s) | Earlier by (s) |
|---|---:|---:|---:|
| F_141 | 128.0 | 87.0 | 41.0 |
| F_190 | 96.1 | 66.5 | 29.6 |
| F_64 | 48.0 | 36.0 | 12.0 |

Both clocks are proxies. The review covers a broader range of violence than first physical contact. The [previous provenance audit](VA30_ALIGNMENT_RESULTS.md) describes the redacted metadata discrepancy. The new cache contains 1,307 CLIP samples. Each treatment crops before its own onset **before** computing temporal features. Original-clock training can therefore include activity already under way according to the AI review. Every source hash and original onset was checked against the training manifest and publisher CSV. No new manual annotations, default model edits or locked-test training.

A linear ranker uses two successive CLIP change vectors and their difference. It contrasts the mean target representation against similar earlier behaviour from the same recording and three hard controls from distinct training recordings. Shot changes and gaps break history. Calibration uses the maximum confirmed score on training and development normals. All eight timing combinations were evaluated. The predeclared endpoints were the original and fully corrected clocks. Intermediate settings were never selected.

[Training roster](outputs/ubi_clock_trial/plan.json) · [Exact training times](outputs/ubi_clock_trial/trial/plan.json) · [All eight comparisons](outputs/ubi_clock_trial/trial/report.json)

## What changed

First warning 1–3 s before published contact on 26 repeatedly studied Re-DID recordings. Five-second cooldown. Mean control rate uses five runs on 68 weak controls totalling 4,817.05 unique seconds. The UBI-only runs repeated identical counts across folds. These are video timestamps with no delivery delay included.

| System | Timely | Premature | Mean control alarms/h |
|---|---:|---:|---:|
| Archived V1 | 1/26 | 8 | 0.75 |
| Existing experimental player | 5/26 | 3 | 1.79 |
| UBI original | 0/26 | 0 | 7.47 |
| UBI corrected | 0/26 | 0 | 0.75 |
| New ranker fitted on Re-DID only | 1/26 | 6 | 10.31 |
| Re-DID plus original | 0/26 | 5 | 11.96 |
| Re-DID plus corrected | 0/26 | 3 | 3.29 |
| Player plus Re-DID-only ranker | 6/26 | 7 | 11.51 |

The Re-DID-only ranker added one timely first warning on 009 at 148.0 s before a 150.667 s boundary. It also produced 69 control alarms across five repeated runs. The joint fits used 16 eligible Re-DID training videos in each fold plus seven UBI sources. A separate post hoc check required the UBI model to add evidence beyond its expected score given the Re-DID score on normal footage. It suppressed the timely warning. The three external UCF event proxies had zero timely warnings across all main comparisons. The corrected UBI model was silent on all three.

[Joint fits](outputs/ubi_clock_trial/trial/joint/report.json) · [Conditional check](outputs/ubi_clock_trial/trial/joint/support/results.json)

## Did the specific corrections matter?

On 25 recordings with both earlier and target scores, the mean fraction of target samples outranking earlier samples increased from 43.97% to 52.12%. The target peak exceeded every earlier peak in 3 versus 7 recordings. A paired 10,000-draw recording bootstrap gave a descriptive difference of +1.11 to +15.29 percentage points at 95%. This only reflects resampling the observed evaluation recordings.

The [placebo study](outputs/ubi_clock_trial/trial/placebo/results.json) refitted 99 arbitrary earlier clocks for the same three changed training IDs, retaining the other four. Times came from a 400 ms grid with at least eight seconds of history and at least three seconds of shift. The mean rank was 50.78%. **30/99** random shifts equalled or exceeded the AI-reviewed result. This exploratory check does not establish that the AI times identify genuine precursors. It also does not estimate first-contact accuracy.

## Reproduce from Component 03 in PowerShell

Requires the existing VA30 files, UBI training media, CPU runtime and cached evaluation inputs. 446 targeted tests passed. Generated checkpoints remain experimental.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.ubi_clock_cache
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.ubi_clock_trial
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.ubi_clock_joint
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.ubi_clock_support
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.ubi_clock_placebo
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_posture_bag.py','tests/test_pair_path.py','tests/test_normal_contrast.py','tests/test_contrast_player.py','tests/test_transition_rescue.py','tests/test_motion_tiles.py','tests/test_motion_recurrence.py','tests/test_single_pass_player.py','tests/test_long_motion_controls.py','tests/test_shifted_recurrence.py','tests/test_paired_tiles.py','tests/test_participant_map.py','tests/test_change_residual.py','tests/test_articulation.py','tests/test_ut_player.py','tests/test_pose_resolution.py','tests/test_solo_pose.py','tests/test_omission_trial.py','tests/test_common_controls.py','tests/test_phase_controls.py','tests/test_phase_check.py','tests/test_phase_player.py','tests/test_reference_guard.py','tests/test_rgb_rescue.py','tests/test_rgb_rescue_gate.py','tests/test_vsd_rank.py','tests/test_xd_fixed_pair.py','tests/test_xd_sound_trial.py','tests/test_scene_surprise.py','tests/test_local_contrast_flow.py','tests/test_alarm_evidence.py','tests/test_c3_alarm_study.py','tests/test_ucf_fixed_transfer.py','tests/test_pair_rank.py','tests/test_pair_persistence.py','tests/test_restart_diagnostics.py','tests/test_restart_challenge.py','tests/test_v1_delivery_pair.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py','tests/test_full_warning_intervention.py','tests/test_caption_bridge.py','tests/test_uca_transport.py','tests/test_uca_motion_witness.py','tests/test_dyad_area.py','tests/test_flow_area.py','tests/test_va30_alignment.py','tests/test_consensus_trial.py','tests/test_peer_warning.py','tests/test_ubi_clock.py']))"
```
