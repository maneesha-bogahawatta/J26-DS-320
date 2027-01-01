# RGB evidence when the pair tracker loses visibility

**Decision** — Keep the existing selective confirmation player. The additional branch recovered score coverage but did not increase timely first warnings. This is exploratory analysis on repeatedly used development data. No new manual annotations, locked test tuning or deployment changes.

## Design

Each of five source folds learned a direction of visual change from existing Re-DID training images with missing tracked pairs. Publisher participant boxes are used for training only. CLIP encodes three views of each selected frame, the original, a participant-region inpaint and an equal-area shifted inpaint. The contrast direction subtracts the mean shifted effect from the participant effect, normalizes each recording's vote, then averages votes. Training contributed 12, 15, 13, 13 and 14 sources respectively. The shifted region may include people and is an imperfect control.

On held-out video, the score uses the latest two RGB embeddings relative to the earlier shot history (12 past samples maximum). It requires three previous observations and no usable tracked pair at the current tick. A cut or gap over 650 ms clears history. Each fold uses its maximum development-control score and a five-second cooldown. No participant masks, contact times or future frames enter scoring.

**Coverage** — Pair tracking provided at least one usable pair in 8/26 target windows. RGB supplied a score in 22/26 including all 18 windows with no usable pair. Four had both at different times. A score does not identify the actors or establish aggression.

## Results

First frame-clock alert 1–3 seconds before published contact. Control exposure totals 4,817.05 seconds over 68 mixed weak controls. No CPU delivery delay was measured. [Archived comparison](CROWD_CONFIRMATION_20261224.md).

| Method | Timely / 26 | Control alarms | Alarms/h |
|---|---:|---:|---:|
| Archived V1 | 1 | 1 | 0.747 |
| Selective confirmation | 5 | 3 | 2.242 |
| Missing-pair contrast | 1 | 121 | 90.429 |
| Shifted-only control | 2 | 386 | 288.475 |
| Prior forecast then contrast | 2 | 0 | 0 |
| Prior forecast then shifted | 0 | 1 | 0.747 |
| Selective confirmation plus forecast-gated contrast | 5 | 3 | 2.242 |

The primary contrast warned prematurely in 20/26. The secondary gate requires a prior repeated-bout forecast within ten seconds in the same shot, followed by a contrast alert. Both branches use CLIP, so this is correlated evidence. The gate reduced observed control alerts but stayed silent on 22/26 fights. Zero observed control alerts cannot establish a zero operational rate.

The gated contrast hits were 005 (1.931 s lead) and 016 (1.833 s). The base system already warned at the same time on 005 and too early on 016 (6.233 s). A later correct alert cannot replace an earlier mistake. The union also introduced a premature warning on 002. The next research question is whether an alert can be withheld prospectively when the evidence is unreliable, without losing existing timely warnings. Any new policy needs fresh validation.

## Replay

From the component directory with existing local caches. The trial uses stored features and fitted forecast outputs. No model download is required.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.rgb_rescue_trial
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.rgb_rescue_gate
```

[Fold replay](outputs/rgb_rescue_20261225/summary.csv) · [Secondary gate](outputs/rgb_rescue_20261225/gate.csv) · [Per-recording times](outputs/rgb_rescue_20261225/gate.json)

294 targeted tests passed including seven new tests for shifted directions, invalid inputs, chronological resets, cooldown, expiry and first-warning preservation.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_posture_bag.py','tests/test_pair_path.py','tests/test_rgb_rescue.py','tests/test_rgb_rescue_gate.py','tests/test_vsd_rank.py','tests/test_xd_fixed_pair.py','tests/test_xd_sound_trial.py','tests/test_scene_surprise.py','tests/test_local_contrast_flow.py','tests/test_alarm_evidence.py','tests/test_c3_alarm_study.py','tests/test_ucf_fixed_transfer.py','tests/test_pair_rank.py','tests/test_pair_persistence.py','tests/test_restart_diagnostics.py','tests/test_restart_challenge.py','tests/test_v1_delivery_pair.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```
