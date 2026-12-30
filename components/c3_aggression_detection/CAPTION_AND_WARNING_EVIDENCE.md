# Can a CCTV warning survive a change of context?

[Recorded CPU example, Re-DID 010](outputs/full_intervention_20261226/pos_010_small/original/replay.html) · [Timing and mask comparison](outputs/full_intervention_20261226/evidence.csv) · [Caption results](outputs/caption_bridge_v1/results.json)

The new text-trained classifier was silent on all 26 development fights. Keep the existing experimental player. Its warning on 010 arrived 1.247 seconds before the published boundary in the repeat replay. This selected recording is a demonstrator, not an estimate of generalisation. The local replay contains footage and runs no live inference.

## Research proposal

Measure whether the first warning is both early and sensitive to participant evidence. A correct timestamp can coincide with camera motion or unrelated people. The proposed evaluation pairs repeat CPU delivery with a full-pipeline region intervention and an equal-area control. This is a research hypothesis. Originality relative to published methods still needs review.

## Training with time-ordered language

The [UCA publisher](https://github.com/Xuange923/Surveillance-Video-Understanding) provides time-aligned surveillance descriptions. We used its previously downloaded training JSON as a new supervision source. For each Fighting, Assault or Abuse source, a fixed lexical filter locates the earliest description mentioning physical action. We keep at most one earlier description overlapping the preceding 1–3 second interval and ending by that boundary. Filters reject specified weapon, outcome and role words. A normal source supplies at most one description. These descriptions can be ambiguous. The lexical boundary is neither a verified contact time nor a verified aggression cue.

The audit retained 15 Fighting, 14 Assault, 11 Abuse and 478 normal sources. [Provenance](outputs/caption_bridge_v1/sources.csv) includes caption indexes and intervals. No caption was added to verified training data. No UCA videos were required. Cross-dataset visual duplicates cannot be excluded using text IDs alone.

The CPU pipeline embeds the descriptions with the existing quantized CLIP text encoder. For each prior description it subtracts the mean of its three closest normal sources and fits a regularized linear direction. At inference only changes in image embeddings are used. We sum the last three changes with weights 1, 2 and 1, normalise and require two consecutive scores above the maximum confirmed training/development normal score. Shot changes and long gaps reset evidence. Identical video logic was used for the simple caption centroid and hand-written prompts.

| Method | Timely first warnings | Premature | Mean control alarms/h | Within-video ranking |
|---|---:|---:|---:|---:|
| Existing experimental guard | 5/26 | 3 | 1.79 | — |
| Hand-written prompts | 0/26 | 0 | 0 | 44.15% |
| Caption centroid | 0/26 | 1 | 0.75 | 48.01% |
| Matched caption direction | 0/26 | 0 | 0 | 45.82% |
| Guard plus matched captions | 5/26 | 3 | 1.79 | — |

Ranking averages the probability that an eligible target tick outranks an earlier tick, with half credit for ties, across 25 comparable recordings. Low rankings suggest that simply lowering the cutoff is unlikely to fix timing. Rates average five folds over the same 68 weak controls (4,817.05 unique seconds). The existing guard's worst fold had 2.99 alarms/h. No locked test fitting or threshold selection.

## Full-pipeline sensitivity check

All five previously timely frame decisions were replayed from the start on CPU. Each replay stopped at its first warning or the original decision timestamp. Publisher participant rectangles were used only after predictions for a separate intervention. We inpainted the available boxes frame by frame, then ran the whole player including detection, motion and appearance. The control moved the masks while preserving pixel counts inside the central crop and full frame. The two masks did not overlap. Temporary videos passed lossless decoded-pixel and timing checks.

| Recording | Previous / repeat console lead (s) | Participants hidden | Shifted control |
|---|---:|---|---|
| 025 | 1.655 / 0.502 | Silent | Silent |
| 010 | 1.193 / 1.247 | Silent | Original time |
| 005 | 1.689 / 1.802 | Silent | Silent |
| 021 | 1.975 / 2.071 | Original time | Original time |
| 023 | 2.533 / 2.438 | No applicable region | No applicable region |

Four of five selected examples repeated the 1–3 second delivery. Only 010 also lost the warning when participant regions were hidden while keeping the original warning under the control. The decision frame was 19.600 s, console time 19.753 s and published boundary 21.000 s. The earlier encoder-only result on 025 did not extend to this full-pipeline intervention. Mask artifacts, other people under shifted masks and incomplete annotations limit causal interpretation. These five selected cases cannot measure independent recall. Sound, network delay and live capture were excluded.

## Reproduction

From Component 03 in PowerShell with the existing archives, caches and model files. Completed intervention receipts are checked and reused. The caption and intervention modules operate separately. The targeted suite passed 410 tests. All 223 embedded replay frames were decoded and the boundary was checked.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.caption_bridge
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.caption_trial
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.full_warning_intervention
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.intervention_evidence
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.checked_replay
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_posture_bag.py','tests/test_pair_path.py','tests/test_normal_contrast.py','tests/test_contrast_player.py','tests/test_transition_rescue.py','tests/test_motion_tiles.py','tests/test_motion_recurrence.py','tests/test_single_pass_player.py','tests/test_long_motion_controls.py','tests/test_shifted_recurrence.py','tests/test_paired_tiles.py','tests/test_participant_map.py','tests/test_change_residual.py','tests/test_articulation.py','tests/test_ut_player.py','tests/test_pose_resolution.py','tests/test_solo_pose.py','tests/test_omission_trial.py','tests/test_common_controls.py','tests/test_phase_controls.py','tests/test_phase_check.py','tests/test_phase_player.py','tests/test_reference_guard.py','tests/test_rgb_rescue.py','tests/test_rgb_rescue_gate.py','tests/test_vsd_rank.py','tests/test_xd_fixed_pair.py','tests/test_xd_sound_trial.py','tests/test_scene_surprise.py','tests/test_local_contrast_flow.py','tests/test_alarm_evidence.py','tests/test_c3_alarm_study.py','tests/test_ucf_fixed_transfer.py','tests/test_pair_rank.py','tests/test_pair_persistence.py','tests/test_restart_diagnostics.py','tests/test_restart_challenge.py','tests/test_v1_delivery_pair.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py','tests/test_full_warning_intervention.py','tests/test_caption_bridge.py']))"
```
