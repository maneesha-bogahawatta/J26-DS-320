# First-warning delivery across all 26 Re-DID development recordings

**Measured CPU playback result** — 4/26 (15.38%) first warnings arrived 1–3 seconds before the published contact boundary. At the source-frame clock, 3/26 (11.54%) were timely. This is a single development run. A descriptive 95% Wilson interval for 4/26 spans 6.15–33.53% assuming independent recordings. Repeated method selection on these videos adds bias that this interval cannot capture.

## Method

The run froze one pass for each of the 26 previously studied recordings, retaining the existing five source folds. It verified publisher file hashes and frame timebases and rejected overlap with the corresponding fitting and calibration sets. Each video ran from the start to its first alarm or the end. The online monitor received no contact time. All frames were paced, with four motion workers. The playback clock begins before decoding after initialization and ends at the console warning. Camera transmission, user interface and operator reaction delay are excluded.

| First warning outcome | Recordings |
|---|---:|
| More than 3 seconds early | 8 |
| 1–3 seconds early inclusive | 4 |
| Less than 1 second early | 0 |
| At or after contact | 5 |
| No warning through end | 9 |

| Clip | Fold | Frame lead in seconds | Delivered lead in seconds |
|---|---:|---:|---:|
| 010 | 0 | 1.400 | 1.249 |
| 005 | 1 | 1.931 | 1.804 |
| 027 | 1 | 1.793 | 1.681 |
| 023 | 4 | 3.138 | 2.879 |

Every first pre-contact frame or absence matched the archived frame results. The audit checked 3,228 decision rows. Recording 023 entered the window through processing delay. Recording 010 missed twice in [prior selected replays](BOUT_UNION_20261223.md). An intentional delay was never applied. The target is sensitive to timing and one recording changes recall by 3.85 percentage points.

## Interpretation

The archived V1 comparison on the same 26 videos was 1/26 at the frame clock. There is no paired V1 wall-clock comparison in this run. The separate [weak normal control study](FAST_CONTROLS_20261223.md) recorded three warnings over 2.74 hours with fold 0. Those negatives cannot measure recall, and that rate excludes premature warnings on positive videos. The two studies do not validate a deployed operating point.

Keep the default unchanged. The major errors are premature entry warnings and silent recordings. A publishable follow-up needs fresh, independently timed contacts and a fixed model operating on both positive and negative footage. Additional replays of these videos can measure timing variability but cannot establish external generalization.

## Evidence and commands

[Per-recording results](outputs/bout_20261223/forecast/watch/union/paced26/results.csv) · [Frozen plan](outputs/bout_20261223/forecast/watch/union/paced26/plan.json) · [Summary](outputs/bout_20261223/forecast/watch/union/paced26/summary.json)

Run from Component 03. Existing results are re-audited. The regression suite passed 166 tests.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.fast_paced_cohort
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```
