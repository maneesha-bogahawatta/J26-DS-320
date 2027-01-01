# External CPU comparison | 18 December 2026

Keep V1 unchanged. Reject the Bus clip-start pilot as a warning candidate. Both were silent in this test. No new fitting or manual annotation.

| Frozen model | First warning 1–3 s before activity | Silent | CAVIAR alarms / 121.8 seconds |
|---|---:|---:|---:|
| V1 | 0/20 | 20 | 0 |
| Bus clip-start pilot | 0/20 | 20 | 0 |

The observed control rate was 0/h for both. Two minutes of negative footage cannot demonstrate a rate below 2.29/h. Verified first-contact recall is unavailable.

## Scope and audit

- [UT-Interaction, Ryoo and Aggarwal, SDHA 2010](https://cvrc.ece.utexas.edu/SDHA2010/Human_Interaction.html). Both continuous sets and the publisher workbook were downloaded. The study uses the first annotated kick, punch or push per recording, including additional actor rows. IDs 2, 4 and 5 follow the published class order, with the start frame divided by file FPS. The action start is a proxy. No post-start frames entered the comparison. This is an external transfer check, not the UT challenge protocol.
- [CAVIAR, University of Edinburgh](https://groups.inf.ed.ac.uk/vision/DATASETS/CAVIAR/CAVIARDATA1/). Walk1, Walk2 and Walk3 had no fight tag in the published XML. Only the annotated frame span was retained, excluding one extra decoded frame per video. All 23 source hashes were distinct.
- The Bus pilot was trained with two provisional positives and 475 negatives. Applying the frozen single-observation probe at each evaluation time is exploratory. Its analytical score upper bound is below 0.0054 against a fixed decision level of 0.5. The archived model cannot produce a positive decision on valid inputs. The bound is specific to this candidate. It does not explain V1's silence.
- Eight tests passed, including an independent outcome recount and the archived Bus bound check. [Results and per-recording rows](outputs/ut_transfer_20261218/comparison.json).

## Replay using the downloaded files and cached features

```powershell
Set-Location components/c3_aggression_detection
$py = "../../outputs/c3_cpu_runtime/python311/python.exe"
& $py -B -m src.ut_external compare
& $py -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_bus_study.py','tests/test_ut_external_results.py']))"
```

Before another transfer study, use a training-only feasibility check on candidate outputs and freeze all choices before opening fresh evaluation recordings.
