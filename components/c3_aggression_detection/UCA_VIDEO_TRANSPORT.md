# Can scene matching transfer a warning to another dataset?

Keep the existing experimental player. Adding caption-guided video predictions contributed one timely warning on Re-DID 019 at 12.8 s before a 14.4 s boundary. The new branch produced eight alarms on six normal-labelled sources. Requiring local motion removed that timely warning. No default model, dashboard or verified labels changed.

## Method and provenance

The [UCA descriptions](https://github.com/Xuange923/Surveillance-Video-Understanding) supplied weak supervision. The first description mentioning physical action supplied a proxy boundary. The prior description provided training context. Neither establishes first contact. Of 40 text-study IDs, five were in the original [UCF-Crime](https://www.crcv.ucf.edu/projects/real-world/) test list and excluded from the video study. All 35 remaining videos (12 Fighting, 13 Assault, 10 Abuse) passed [pinned mirror](https://huggingface.co/datasets/AllenXeon/ucf_crime/tree/84441ac4fa14521ff8cf2373b53eb0894c3ecd3d) checksum and timing checks. The earlier text study used the caption split. Do not use the UCF test set to evaluate that earlier model.

We used up to 12 seconds preceding the proxy and up to 24 seconds from each of 12 normal training sources. The [screen](outputs/uca_video_v1/trial/screen.csv) rejected one normal source for visual similarity to a control. This screen compared three adjacent nearest frames with cosine similarity above 0.98 using a bank including evaluation footage. It cannot rule out all duplicates. This is exploratory development.

A linear ranker learned temporal CLIP changes against earlier history and hard normal examples. Balanced optimal transport matched scenes while limiting each normal source's total weight. Caption attention weighted the 1–3 s training window. Inference used only past and current video. The threshold was the highest two-tick confirmed score on training and development normals. A five-second cooldown followed accepted alarms. The new motion check required same-tick local CNN evidence above the 95th percentile at each development normal's strongest eligible semantic response. With eight sources per fold this equals their maximum. Missing motion fails closed. No thresholds were optimized on the evaluation outcomes.

## CPU comparison

First alarm 1–3 seconds before published contact, 26 previously used Re-DID recordings across five development folds. Earlier first alarms count as premature even if a later alarm would qualify. These are video timestamps. Live delivery delay is excluded. Control rates average five runs on the same 68 weak controls (4,817.05 unique seconds). Assigned uses each control once. Rates exclude premature alarms on fight recordings.

| Policy | Timely | Premature | Mean alarms/h | Assigned | Worst fold |
|---|---:|---:|---:|---:|---:|
| V1 | 1/26 (3.85%) | 8 | 0.75 | 0.75 | 0.75 |
| Existing experimental player | 5/26 (19.23%) | 3 | 1.79 | 0.75 | 2.99 |
| Uniform | 0/26 | 1 | 4.48 | 4.48 | 4.48 |
| Transport | 0/26 | 5 | 5.23 | 5.23 | 5.23 |
| Transport with captions | 1/26 | 3 | 5.98 | 5.98 | 5.98 |
| Player plus caption branch | 6/26 (23.08%) | 6 | 7.47 | 6.73 | 8.97 |
| Caption branch requiring motion | 0/26 | 1 | 1.79 | 2.24 | 2.24 |
| Player plus motion-checked branch | 5/26 (19.23%) | 4 | 3.29 | 2.99 | 4.48 |

[Video trial](outputs/uca_video_v1/trial/report.json) · [Motion check](outputs/uca_video_v1/trial/witness/report.json) · [First alarms](outputs/uca_video_v1/trial/witness/events.json) · [Source sensitivity](outputs/uca_video_v1/trial/witness/stability.json)

## What transfers?

Holding out one action category at a time, 32/35 recordings had both earlier and target scores. The target beat earlier scores 53.63% with uniform weights, 54.20% with transport and 54.79% with added captions. The caption effect was +0.58 percentage points (95% paired bootstrap range −1.97 to +3.01). On 25 comparable Re-DID recordings the caption rank was 49.67%. A lower threshold alone cannot address poor ordering.

Across 10,000 paired recording resamples with fixed predictions, combining the player and caption branch changed timely recall by +3.85 points (0 to +11.54) and alarms/h by +5.68 (+1.78 to +11.27). All fold observations for a control stayed together. The existing player's own ranges were 3.85–34.62% and 0.16–4.37/h. These descriptive intervals omit model fitting and repeated experiment selection. Independent deployment performance remains unknown. Next test participant-local evidence against scene-only controls on separate recordings before adding another warning branch.

## Reproduce from the component directory in PowerShell

Requires the existing CPU runtime, caption inventory, local caches, motion checkpoints and recorded reference trials. The first command can download missing training footage.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.uca_video_fetch
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.uca_backgrounds
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.uca_video_cache
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.uca_transfer_trial
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.uca_motion_witness
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.uca_stability
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_posture_bag.py','tests/test_pair_path.py','tests/test_normal_contrast.py','tests/test_contrast_player.py','tests/test_transition_rescue.py','tests/test_motion_tiles.py','tests/test_motion_recurrence.py','tests/test_single_pass_player.py','tests/test_long_motion_controls.py','tests/test_shifted_recurrence.py','tests/test_paired_tiles.py','tests/test_participant_map.py','tests/test_change_residual.py','tests/test_articulation.py','tests/test_ut_player.py','tests/test_pose_resolution.py','tests/test_solo_pose.py','tests/test_omission_trial.py','tests/test_common_controls.py','tests/test_phase_controls.py','tests/test_phase_check.py','tests/test_phase_player.py','tests/test_reference_guard.py','tests/test_rgb_rescue.py','tests/test_rgb_rescue_gate.py','tests/test_vsd_rank.py','tests/test_xd_fixed_pair.py','tests/test_xd_sound_trial.py','tests/test_scene_surprise.py','tests/test_local_contrast_flow.py','tests/test_alarm_evidence.py','tests/test_c3_alarm_study.py','tests/test_ucf_fixed_transfer.py','tests/test_pair_rank.py','tests/test_pair_persistence.py','tests/test_restart_diagnostics.py','tests/test_restart_challenge.py','tests/test_v1_delivery_pair.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py','tests/test_full_warning_intervention.py','tests/test_caption_bridge.py','tests/test_uca_transport.py','tests/test_uca_motion_witness.py']))"
```

422 targeted tests passed. The stability analysis separately recomputed hit counts and mean alarm rates from the event records.
