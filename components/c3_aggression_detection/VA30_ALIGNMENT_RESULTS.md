# Before which event? A two-clock audit of CCTV anticipation

**Decision.** Keep the default checkpoint and experimental player unchanged. Neither V1, the player, nor either newly fitted model produced a timely first warning on three additional UCF recordings. The new recordings test AI-reviewed violence onset. They cannot verify first physical contact.

## Why the earlier caption experiment is unreliable

We joined the 35 UCF training recordings to [VA30 v3](https://github.com/nathangamache/violence_anticipation/tree/master/benchmark/v3), the [HIVAU training annotations](https://github.com/pipixin321/HolmesVAU/tree/master/HIVAU-70k/raw_annotations) and the [public correction list](https://github.com/nathangamache/violence_anticipation/tree/master/benchmark/labels_v3). HIVAU activity intervals sometimes include context. We used the earliest start regardless of file order. VA30 applies [AI visual review](https://github.com/nathangamache/violence_anticipation#caveats) to some events. The public redacted corrections file has a different hash from the one referenced in the event metadata. We recorded the actual hashes and cross-checked selected onset values. This does not authenticate the unredacted file.

Of 33 recordings with both timing values, **19 entire caption training windows started at or after the catalog start**. This measures disagreement between imperfect clocks. It does not show that 19 clips contained physical contact in the training window. The previous caption results should not be cited as verified early warnings.

[Per-source audit](outputs/va30_alignment_v1/alignment.csv) · [Input fingerprints](outputs/va30_alignment_v1/alignment.json)

Of 35 originals, four lacked a usable or undisputed start, seven had under three seconds of context and 17 had disjoint intervals. Three Fighting clips and four other clips remained. V1 and the frozen fold-0 player stayed silent on the three Fighting clips up to the earlier boundary. These three then entered training and are excluded from external evaluation.

## Experiment

For caption boundary C and catalog start E, accept samples from max(C,E) − 3 through min(C,E) − 1 only if the interval has positive length. Reject disputed timing and truncate the embedding sequence before computing history. The two timing sources may share annotation material. Agreement is provisional and offers no independent confirmation.

We refitted the CLIP change ranker with balanced optimal transport on CPU. The primary model used seven target samples from three Fighting sources. The exploratory pooled model used 23 samples from seven sources including Abuse and Assault. Both used 11 previously screened normal training sources. Each recording has one vote. Both thresholds use the previous calibration rule on normal training and development footage. Adjacent decisions must agree. There are no new manual annotations.

| Model | First warning 1–3 s before Re-DID contact | Premature | Mean control alarms/h |
|---|---:|---:|---:|
| V1 | 1/26 | 8 | 0.75 |
| Experimental player | 5/26 | 3 | 1.79 |
| Previous transport | 0/26 | 5 | 5.23 |
| Fighting intersection | 0/26 | 0 | 1.49 |
| Pooled intersection | 0/26 | 2 | 0.00 |
| Player plus Fighting intersection | 5/26 | 3 | 3.29 |
| Player plus pooled intersection | 5/26 | 5 | 1.79 |

[Development results](outputs/va30_alignment_v1/consensus/results.json) use video time, reused Re-DID recordings and five runs over the same 68 weak controls (4,817.05 unique seconds). The new models change both sample count and timing. Lower alarm counts alone are insufficient evidence of improvement.

## New source replay

Selected all three additional UCF training-split Fighting sources outside the 35 with a first-event review verdict of keep, earlier or later and at least three seconds of history. Checked filenames against the original train and test lists, video sizes, SHA-256 against the [pinned mirror](https://huggingface.co/datasets/AllenXeon/ucf_crime/tree/84441ac4fa14521ff8cf2373b53eb0894c3ecd3d), frame counts, FPS and corrected event times. Source separation by ID and digest cannot exclude edited duplicates. The AI review question covers more than unarmed fights. No timestamp was edited by hand.

| Source | Original → AI proxy (s) | Ticks | Fighting peak earlier / target | Pooled peak earlier / target |
|---|---:|---:|---:|---:|
| 051 | 38.333 → 42.5 | 107 | 0.09249 / 0.05448 | 0.16116 / 0.07823 |
| 008 | 332.667 → 216.0 | 540 | 0.10165 / −0.04956 | 0.19421 / 0.03566 |
| 050 | 236.7 → 236.7 | 592 | 0.13649 / 0.03659 | 0.20505 / 0.03396 |

All four systems stayed silent throughout 495.2 seconds from the first frame to immediately before each proxy. V1 produced 1,230 usable scores across 1,239 ticks despite an optional tqdm import warning. The player ran at recording pace with sound disabled. V1 and new models were evaluated offline. The new models had five eligible target ticks per recording. For each new model, the maximum earlier confirmed score exceeded the target maximum in all three recordings. Any fixed cutoff that accepts a target score also accepts an earlier score. These fight prefixes cannot estimate false alarms per hour on no-fight footage. No operational readiness claim.

[New sources](outputs/va30_alignment_v1/external/plan.json) · [V1](outputs/va30_alignment_v1/external/v1/summary.json) · [Player](outputs/va30_alignment_v1/external/player/summary.json) · [New models](outputs/va30_alignment_v1/consensus/external/results.json)

## Reproduction

From Component 03 in PowerShell with the existing metadata, caches, checkpoints and local CPU runtime. The fetch command uses local receipts if available. Replays reuse saved traces.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.va30_alignment
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.va30_fresh
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.va30_player
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.va30_v1
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.va30_player --external
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.va30_v1 --external
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.consensus_trial
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.consensus_external
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_posture_bag.py','tests/test_pair_path.py','tests/test_normal_contrast.py','tests/test_contrast_player.py','tests/test_transition_rescue.py','tests/test_motion_tiles.py','tests/test_motion_recurrence.py','tests/test_single_pass_player.py','tests/test_long_motion_controls.py','tests/test_shifted_recurrence.py','tests/test_paired_tiles.py','tests/test_participant_map.py','tests/test_change_residual.py','tests/test_articulation.py','tests/test_ut_player.py','tests/test_pose_resolution.py','tests/test_solo_pose.py','tests/test_omission_trial.py','tests/test_common_controls.py','tests/test_phase_controls.py','tests/test_phase_check.py','tests/test_phase_player.py','tests/test_reference_guard.py','tests/test_rgb_rescue.py','tests/test_rgb_rescue_gate.py','tests/test_vsd_rank.py','tests/test_xd_fixed_pair.py','tests/test_xd_sound_trial.py','tests/test_scene_surprise.py','tests/test_local_contrast_flow.py','tests/test_alarm_evidence.py','tests/test_c3_alarm_study.py','tests/test_ucf_fixed_transfer.py','tests/test_pair_rank.py','tests/test_pair_persistence.py','tests/test_restart_diagnostics.py','tests/test_restart_challenge.py','tests/test_v1_delivery_pair.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py','tests/test_full_warning_intervention.py','tests/test_caption_bridge.py','tests/test_uca_transport.py','tests/test_uca_motion_witness.py','tests/test_dyad_area.py','tests/test_flow_area.py','tests/test_va30_alignment.py','tests/test_consensus_trial.py']))"
```

435 targeted tests passed including overlap, clock, endpoint, causal crop and scene-reset checks. The next training objective should explicitly penalize the strongest earlier moment in the same recording. Preserve these three recordings as reported evaluation cases and use separate sources for future confirmation.
