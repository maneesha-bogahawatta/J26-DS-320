# Re-DID | Paired five-fold CPU experiment | 17 December 2026

**Decision** Retain V1. Kernel logistic regression recorded two additional timely first warnings in aggregate, with 53 additional false alarms. Neither met the joint target of recall above 13.33% and a false alarm rate below 2.29/hour.

| Model | Timely first warning | Recall | Earlier | Later | Silent | False alarms | Per hour |
|---|---:|---:|---:|---:|---:|---:|---:|
| V1, archived and recounted | 1/26 | 3.85% | 8 | 0 | 17 | 0 | 0.00 |
| Kernel logistic regression | 3/26 | 11.54% | 15 | 0 | 8 | 53 | 240.59 |

## Interpreting V1

The 26 outcomes comprise eight early, one timely and 17 silent recordings. All had some usable predictions. Five had at least one warning in the target interval, four of them preceded by another warning. Counting all five would report 19.23% for a different question. Three folds had no warnings on any positive recording. This describes the errors but does not isolate their root cause. The new method had four recordings with any in-window warning, versus five for V1. The two sets of timely first warnings did not overlap. The difference in first-warning recall is exploratory.

| Fold | Fight recordings | V1 timely | New timely | V1 false alarms | New false alarms |
|---|---:|---:|---:|---:|---:|
| 1 | 6 | 1 | 1 | 0 | 17 |
| 2 | 5 | 0 | 0 | 0 | 4 |
| 3 | 5 | 0 | 0 | 0 | 16 |
| 4 | 5 | 0 | 1 | 0 | 14 |
| 5 | 5 | 0 | 1 | 0 | 2 |

## Scope and checks

Each fight contributed once to out-of-fold evaluation. The same 18 controls were assigned to the same folds as in the archived comparison. The two dancing recordings contributed 5 new false alarms and 16 CUHK Avenue controls contributed 48. Exposure was 793.05 seconds, so the observed V1 zero is imprecise. Averaging rates from each fold on all controls separately gave 0.00 and 223.34/hour respectively. These repeats are not additional exposure.

Five fresh CPU fits reused cached video representations. The candidate used Re-DID only for training and development. V1 included auxiliary UBI data. Model family and training data both differed. No new manual annotations or locked UBI footage were used. All folds were frozen before the new evaluation. The recordings were previously studied. [Re-DID](https://loki.disi.unitn.it/~ReDID/) documents interaction contact in dashcam and other recordings. Generalization to fixed CCTV remains unknown.

38 tests passed. A complete second run reproduced the comparison file contents. Independent recounts agreed with both summaries. No default checkpoint or dashboard changes.

[Protocol](outputs/redid26_cpu_20261217/kernel_cv/protocol.json) · [Results](outputs/redid26_cpu_20261217/kernel_cv/comparison.json) · [Archived V1](outputs/redid26_cpu_20261217/v1_cv/comparison.json)

From the project root in PowerShell

```powershell
Set-Location .\components\c3_aggression_detection
$python = '..\..\outputs\c3_cpu_runtime\python311\python.exe'
& $python -B -m src.redid26_kernel_cv --out "outputs/redid26_cpu_20261217/kernel_$(Get-Date -Format yyyyMMdd_HHmmss)"
& $python -B -m unittest discover -s tests -p 'test_redid26*.py'
```
