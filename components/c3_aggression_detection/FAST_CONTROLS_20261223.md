# Frozen hybrid on additional UBI-Fights validation footage

## Outcome

All ten recordings completed. Over 9,866.667 seconds (2 h 44 min 27 s rounded), the hybrid emitted three warnings across 24,667 decisions. The observed rate was **1.095 alarms/hour** if all weak normal labels are correct. Eight recordings were silent. The one-sided 95% exact Poisson upper bound is 2.83/h (solve P[X ≤ 3] = 0.05 for the mean, then divide by exposure in hours). Even under a constant independent event rate assumption, this leaves the 2.29/h limit unconfirmed. Correlated events within recordings can invalidate that assumption.

| Subset | Seconds | Warnings | Alarms/hour |
|---|---:|---:|---:|
| First nine | 4,832 | 2 | 1.490 |
| Longest recording | 5,034.667 | 1 | 0.715 |
| All | 9,866.667 | 3 | 1.095 |

Dropping one recording at a time gives 0.385–1.490/h. Two alerts occurred on n_764_0_0_1_0 at 331.6 and 450.4 s. The other occurred on n_767_1_0_1_0 at 1,065.2 s. All came from the actor branch. Of 18 actor candidates, 15 passed the entry check and 12 of those were suppressed by the motion veto. There were no forecast proposals. Silence on controls alone does not demonstrate useful anticipation.

## Scope

The CPU replay used fixed fold 0, actor-only plus fast watch, four motion workers and no wall-clock pacing. The roster and model hashes were saved before inference. Selection used the remaining weak normal validation recordings from the existing eligibility filter, excluding known study IDs and overlapping groups or file hashes. No new manual labels or locked test videos were used. Validation footage is not a blind external test.

The [paired development study](BOUT_UNION_20261223.md) measured a different cohort. Never combine the new rate with the simulated recall as a single operating point. No V1 predictions were measured on these ten recordings. First-contact recall is undefined here. A new paired evaluation still needs independently timed fights.

## Reproduce from Component 03

The runner checks existing summaries and timelines on a repeat invocation. Preserve the frozen plan and completed outputs.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.fast_controls
Get-Content outputs/bout_20261223/forecast/fast_controls/completed_10.json
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_controls.py']))"
```

Seven targeted tests passed. They check exposure, actor and forecast hashes, script provenance, overlapping branch events and consistency of alarm totals. The [per-video summary](outputs/bout_20261223/forecast/fast_controls/completed_10.json) and adjacent per-recording timelines contain the recorded evidence.
