# Can short spatial memory recover a missed warning?

**Keep the earlier model.** The new monitor recovered a warning 1.602 seconds before contact on 025. In the complete CPU replay it lost two timing-sensitive hits. It produced 3/26 timely first warnings versus 4/26 in the [earlier CPU replay](FAST_PACED_COHORT_20261223.md). Different runtime conditions can change both counts.

## Method

Among 14 previously silent pre-contact prefixes, only 025 had an actor candidate in the target window with a simulated 200 ms delay. It occurred 1.84 seconds before contact. An overlapping pair had been detected 1.2 seconds earlier. At the proposal, one detection remained. The count-rise gate rejected the proposal.

In the exploratory alternative, accept the spatial condition when exactly two overlapping person detections collapse to one, each successive singleton overlaps the preceding detection by at least 0.3 IoU, and the pair remains within the preceding two seconds. Reset on scene changes, missing detections in the chain or gaps above 0.6 s. Require the existing AI actor proposal and motion veto for this path and keep the five-second cooldown. Both branches require person observations at two separate ticks. Overlap is a spatial proxy. It does not prove occlusion, identity continuity or intent.

The rule was designed after inspecting 025, so the recovered event demonstrates feasibility only. All checkpoints remained unchanged. No fresh human labels or locked test data were used.

## Results

| Method | Frame time | Simulated +200 ms | Measured CPU | Premature on CPU |
|---|---:|---:|---:|---:|
| Previous hybrid | 3/26 | 4/26 | 4/26 | 8 |
| Visibility and overlap | 4/26 | 5/26 | 3/26 | 6 |

Each measured run used one paced pass over all 26 development videos. The measured clock includes decoding and console output after loading. It excludes camera and dashboard transport. The new run reproduced all 26 expected first pre-contact frame outcomes. Timely leads were 1.602 s (025), 1.775 s (005) and 1.677 s (027). Lead on 010 was 0.958 s and on 023 was 3.014 s. Sixteen had no pre-contact alert. Never round lead times before scoring.

On archived controls the new gate emitted 3 alarms in 4,817.05 s (2.24/h), zero on 19 more short controls, 2 in 9,866.67 s of additional UBI footage (0.73/h) and zero in 2,696.30 s of dance footage. These use stored AI proposals and replayed detector evidence. The two-observation rule accounts for the UBI reduction. The overlap path caused no additional control warnings. These are development analyses and do not establish generalization.

## Reproduce from Component 03

The first command demonstrates the recovered clip using its held-out fold. Subsequent commands replay the archived comparison and verify the complete cohort. Existing playback summaries are reused.

```powershell
$stamp = Get-Date -Format yyyyMMddHHmmss
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.overlap_monitor --video outputs/first_contact_full_v1/redid/pos_025_small.avi --fold 0 --out "outputs/bout_20261223/demo025_$stamp"
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.overlap_trial
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.overlap_paced
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```

183 targeted tests passed. [Measured results](outputs/bout_20261223/forecast/watch/union/person_support/overlap/paced/results.csv) · [Frame comparison](outputs/bout_20261223/forecast/watch/union/person_support/overlap/comparison.csv)
