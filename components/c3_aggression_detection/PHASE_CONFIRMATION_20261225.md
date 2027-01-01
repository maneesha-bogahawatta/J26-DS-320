# Checking a warning against an earlier RGB sample

**Exploratory CPU prototype, 25 December 2026.** On the original frame clock, timely first warnings rose from 5/26 to 6/26. The extra hit was a recording already examined while designing the rule. A shifted-clock challenge stayed at 3/26. No evidence yet establishes an improvement on independent videos.

## Research question

Can a second temporal view avoid a premature alarm while preserving evidence of an approaching fight? The earlier [sampling study](WARNING_STABILITY_20261225.md) found that moving the first decision by 200 ms changed which clips received timely warnings.

The new player keeps the primary CLIP, detector and motion policy fixed. A parallel branch uses the same fold's CLIP appearance and retrieval heads on frames at or immediately before 200 ms prior to each primary decision. Support requires smoothed appearance above 0.5 and positive retrieval margin. Both views share weights and recording content. Their errors can be correlated.

If support is absent, the internal proposal waits for at most five seconds, the existing cooldown. A cut or observation gap above 600 ms clears the wait. The first supporting decision issues the console warning at its current time. A proposal is silent. No warning is backdated. This is an inference policy contribution to investigate, with no retraining or new human annotations. Novelty relative to all published work is unverified.

## Original schedule

| Policy | Timely first warnings | Premature | Control alarms | Alarms/h |
|---|---:|---:|---:|---:|
| Archived V1 | 1/26 (3.85%) | See prior report | 1 | 0.747 |
| Selective confirmation | 5/26 (19.23%) | 5 | 3 | 2.242 |
| Offset check only | 5/26 (19.23%) | 4 | 3 | 2.242 |
| Offset check with waiting | 6/26 (23.08%) | 4 | 3 | 2.242 |

[Archived V1](V1_PAIRED_DELIVERY_20261224.md) and [new frame-time comparison](outputs/phase_confirm_20261225/comparison.csv). Same repeatedly studied 26 Re-DID recordings and 68 mixed weak controls (4,817.05 seconds). Three alarms are just below the 2.29/h budget. One more would give 2.99/h. The method did not reduce control alarms.

Conditional replay reused the fixed primary event list. All 13 proposals underwent fresh offset RGB inference, including all three controls. No additional warning is possible without a proposal. Twelve were immediately supported. Only 003 required a longer replay. On this clip, the 8.0 s proposal was silent. The console warning arrived at 10.947 s before the published 13.60 s contact, yielding 2.653 s of lead. The rule was developed after inspecting this clip. Removing it eliminates the gain.

Six selected cases (five previous timely hits and the rejected proposal) were decoded again with both branches and paced on CPU. [Measured leads](outputs/phase_confirm_20261225/selected.csv) ranged from 1.217 to 2.653 seconds after startup. These selected runs do not establish elapsed-time recall across all recordings. The player emits research console messages only. It has no camera transport or operational notification delay.

## Sampling stress test

With primary decisions starting at 200 ms the original and new policies both obtained 3/26 (11.54%). The new method had five premature, one late and 17 silent recordings. The three timely sources were 003, 005 and 023. All three were also timely on the original grid, versus two shared successes before. This falls short of recall above 13.33% across both grids. [Shifted results](outputs/phase_confirm_20261225/stress.csv) use archived primary first proposals and fresh offset checks. All waits resolved within five seconds. Shifted control alarms remain unmeasured. Keep this separate from the default model.

## Run from components/c3_aggression_detection

Fold 1 is the held-out assignment for 003. Choose a new output folder each time. The player receives no contact time.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.phase_player --fold 1 --video outputs/first_contact_full_v1/redid/pos_003_small.avi --out "outputs/phase_demo_$(Get-Date -Format yyyyMMdd_HHmmss)"
```

Reproduce the analysis with the existing local caches and model files. The selected playback command reuses saved traces where present.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.phase_confirm
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.phase_delivery
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.phase_recount
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.phase_stress
```

304 targeted tests passed, including clock ordering, past-only frames, expiration, scene reset, delayed confirmation and cooldown. The subsequent stress script ran on all 26 sources.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_posture_bag.py','tests/test_pair_path.py','tests/test_phase_check.py','tests/test_phase_player.py','tests/test_reference_guard.py','tests/test_rgb_rescue.py','tests/test_rgb_rescue_gate.py','tests/test_vsd_rank.py','tests/test_xd_fixed_pair.py','tests/test_xd_sound_trial.py','tests/test_scene_surprise.py','tests/test_local_contrast_flow.py','tests/test_alarm_evidence.py','tests/test_c3_alarm_study.py','tests/test_ucf_fixed_transfer.py','tests/test_pair_rank.py','tests/test_pair_persistence.py','tests/test_restart_diagnostics.py','tests/test_restart_challenge.py','tests/test_v1_delivery_pair.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```
