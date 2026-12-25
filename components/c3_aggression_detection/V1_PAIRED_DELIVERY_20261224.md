# Measured first-warning comparison on the same 26 recordings

**Exploratory finding.** Selective confirmation delivered a first warning 1–3 seconds before published contact on 5/26 videos (19.23%). V1 delivered 2/26 (7.69%). The observed difference is 11.54 percentage points. The two models succeeded on different videos. This small, repeatedly studied cohort does not establish superiority on fresh recordings.

| Endpoint | V1 | Selective confirmation |
|---|---:|---:|
| Timely first alarm by frame clock | 1/26 | 5/26 |
| Timely first alarm by CPU elapsed clock | 2/26 | 5/26 |
| Premature by CPU elapsed clock | 7 | 5 |
| No warning delivered before contact | 17 | 16 |
| Under 1 s lead, before contact | 0 | 0 |
| Earlier 68-control replay, all alarms | 1 | 3 |
| Earlier 68-control replay, alarms/h | 0.747 | 2.242 |

## What changed with timing

The [earlier selective-confirmation run](CROWD_CONFIRMATION_20261224.md) supplied audited elapsed traces. V1 now uses the original full-precision V-JEPA 2.1 CPU encoder and saved fold heads, four encoder threads, no frame dropping and the same 26 Re-DID files and source folds. Both clocks include decoding, inference and console output after initialization. Runs were sequential at different times, with no guarantee of equal CPU load. Camera transport and user interface delays are excluded.

Only the first alarm counts. The V1 evaluator stops at the first alarm or the first completed decision reaching the contact deadline on the wall clock. No subsequent decision can arrive before contact. The player receives neither labels nor a stopping deadline. The evaluator checked all 1,230 V1 decisions for clock and coverage errors and compared the processed prefix against the recorded V1 first warning. Full frame-clock results use archived predictions even where inference ran behind. The earlier 68-control counts come from the offline frame replay over 4,817.05 seconds. They are not new paced runs. V1 emitted fewer control warnings.

| Timely only for | Recording | Frame lead (s) | Delivered lead (s) |
|---|---|---:|---:|
| V1 | 002 | 4.759 | 1.846 |
| V1 | 020 | 2.034 | 1.359 |
| Selective | 005 | 1.931 | 1.835 |
| Selective | 010 | 1.400 | 1.278 |
| Selective | 023 | 2.690 | 2.589 |
| Selective | 025 | 1.840 | 1.695 |
| Selective | 027 | 1.793 | 1.666 |

V1's additional hit on 002 is sensitive to computation time. Processing delivered a 6.828 s frame at 9.740 s, moving an otherwise premature warning into the scoring interval. The system must never deliberately delay an alarm to improve this metric.

## Limits for a paper

There were 5 selective-only successes, 2 V1-only successes, zero shared successes and 19 shared misses. The descriptive two-sided exact McNemar calculation on seven discordant pairs gives 2 × (1 + 7 + 21) / 128 = 0.453. Model selection on these recordings precludes confirmatory inference. Combining both alert streams would not automatically yield seven successes because earlier alarms take precedence. For example, V1 warned prematurely on 025, 010 and 023.

The pinned local encoder ran despite an optional tqdm import warning and package deprecation warnings. No new human labels, training, threshold changes, locked test evaluation or dashboard changes were made. Independent timed positives remain necessary.

## Reproduce from Component 03

The comparison script checks existing traces, so an identical rerun does not overwrite the original timings.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.v1_delivery_pair
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_v1_delivery_pair.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```

207 targeted tests passed. [Per-video pairings](outputs/bout_20261223/forecast/watch/union/person_support/overlap/crowd/paced/paired_v1/paired.csv) · [Measurement plan](outputs/bout_20261223/forecast/watch/union/person_support/overlap/crowd/paced/paired_v1/plan.json) · [Counts](outputs/bout_20261223/forecast/watch/union/person_support/overlap/crowd/paced/paired_v1/summary.json)
