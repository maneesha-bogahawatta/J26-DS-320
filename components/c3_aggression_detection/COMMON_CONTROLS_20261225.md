# How much does the training split affect false alarms?

**Decision** — The pooled estimate of 2.24 alarms/hour does not establish that C3 meets its false-alarm target. Keep the current prototype experimental. The comparison below evaluates every frozen model on identical footage before any model selection or additional training.

## Paired control replay

The earlier protocol assigned 47, 6, 6, 5 and 4 control recordings respectively to the five folds. The new protocol checked source identifiers and media digests against each fold's training and development lists and excluded locked test media. It then reused the existing CPU models and cached full visual histories. New motion checks and offset RGB verification were performed at the relevant proposals. Replays reproduced the assigned model's prior event list on every control.

| Frozen fold | Timely / held-out positive sources | Original assigned controls | Alarms on same 68 | All alarms/h | UBI-only alarms/h |
|---|---:|---:|---:|---:|---:|
| 0 | 2/6 | 47 | 3 | 2.242 | 2.684 |
| 1 | 3/5 | 6 | 6 | 4.484 | 5.368 |
| 2 | 0/5 | 6 | 10 | 7.473 | 8.946 |
| 3 | 0/5 | 5 | 7 | 5.231 | 6.262 |
| 4 | 1/5 | 4 | 3 | 2.242 | 2.684 |

The [original positive frame-time results](outputs/phase_controls_20261225/first.csv) retain source separation. Never score a positive with an alternative fold that trained on it. The 6/26 figure is cross-validated development recall, not the performance of a single deployment checkpoint. Recording 003 informed the policy design.

Each model saw the same 4,817.05 seconds. The equal-weight mean rate was 4.33/h. Repeated replay does not create more independent footage. All alarms occurred within 4,024 seconds of UBI footage (50 sources). The 16 Avenue and two dancing controls supplied 793.05 alarm-free seconds. Every fold exceeded 2.29/h on UBI alone. These are weak control labels, without new human review. As in the [decoder audit](PHASE_CONTROL_RESULTS_20261225.md), n_379 remains included. Excluding it leaves 2, 4, 6, 3 and 2 alarms over 4,625.05 seconds per model.

## Failure mechanism

[Upstream diagnostics](outputs/common_controls_20261225/origins.csv) inspect the proposal tick and the preceding tick because crowd confirmation can take one extra sample. Of 29 proposals across repeated replays, 16 had just a forecast-watch signal, 12 had just an actor signal and one had both. All 29 generated warnings after the offset check. Both paths can cause errors. All five folds warned on n_337 and n_379. Four warned on n_598. The three previously assigned control alarms had actor evidence only, concealing the forecast branch's error rate. These six triggering recordings must remain evaluation data. No threshold was fit to them.

## Independent data screen

The [Re-DID publisher](https://loki.disi.unitn.it/~ReDID/) specifies a contact-based onset. I found no additional matched release in this search. [FightFlow](https://github.com/krishmula/fightflow/blob/main/docs/how-to-annotate.md) marks full arm extension. [RefineVAD](https://huggingface.co/datasets/JunheeLee/RefineVAD_Dataset/blob/main/README.md) distributes features without raw video and original annotations. [URBANITE](https://github.com/Vicomtech/Urbanite) defines the victim impact marker for Hit separately from Fight. These cannot directly verify physical fight contact for C3.

## Reproduction

From Component 03 with existing caches and checkpoints. [Model comparison CSV](outputs/common_controls_20261225/summary.csv). 311 targeted tests passed including new checks for source overlap and causal offsets. The subsequent trigger audit ran directly on the recorded proposals.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.common_controls
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.common_control_sources
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_posture_bag.py','tests/test_pair_path.py','tests/test_common_controls.py','tests/test_phase_controls.py','tests/test_phase_check.py','tests/test_phase_player.py','tests/test_reference_guard.py','tests/test_rgb_rescue.py','tests/test_rgb_rescue_gate.py','tests/test_vsd_rank.py','tests/test_xd_fixed_pair.py','tests/test_xd_sound_trial.py','tests/test_scene_surprise.py','tests/test_local_contrast_flow.py','tests/test_alarm_evidence.py','tests/test_c3_alarm_study.py','tests/test_ucf_fixed_transfer.py','tests/test_pair_rank.py','tests/test_pair_persistence.py','tests/test_restart_diagnostics.py','tests/test_restart_challenge.py','tests/test_v1_delivery_pair.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```
