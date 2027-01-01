# Re-DID | Full-history CPU comparison | 17 December 2026

**Keep V1 unchanged.** The new residual neural network did not improve the paired comparison. No new manual annotations or UBI/XD training examples were used for the candidate.

## Matched comparison

V1 had already used 16 of the 26 fight recordings for fitting and four for development. Both models were evaluated on the six remaining recordings from the start of each video up to the first publisher contact. Only the first warning counted. The recordings had been examined in earlier experiments, so this is exploratory. V1 used its existing checkpoint and cached features. The new candidate was trained from scratch on CPU. The two models do not have identical training material.

| Model | Timely first warning | Recall | Too early | No warning | False alarms | Observed per hour |
|---|---:|---:|---:|---:|---:|---:|
| V1 | 1/6 | 16.67% | 4 | 1 | 0 | 0.00 |
| New residual network | 0/6 | 0% | 1 | 5 | 2 | 9.08 |

The two held-out Re-DID dancing controls provided 179.93 seconds and neither model recorded an alarm. The 16 CUHK Avenue normal recordings contributed 613.12 seconds and both new false alarms. Total exposure was 793.05 seconds. This small sample cannot establish a reliable population rate. Under a constant Poisson assumption, even zero alarms over this exposure has a one-sided 95% upper limit of 13.60 per hour.

## All 26 recordings

Five recording-level folds held out 6, 5, 5, 5 and 5 videos. Every fight recording was scored once by models that excluded it from both fitting and selection. The first fold is the paired comparison above. The new model produced 0/26 timely first warnings, six earlier than the target and 20 silent. The 18 controls were evaluated once in the paired fold. Their exposure was not multiplied across folds. An all-26 V1 score would mix previously fitted and held-out examples.

A separate three-seed research ensemble was then fitted on all 26 fights plus two Re-DID dancing controls. Its checkpoint has no independent recall estimate. The fold estimates are not scores for this final refit. No integration or model promotion was performed.

[Publisher](https://loki.disi.unitn.it/~ReDID/) contact times are interaction boundaries. The videos come from dashcams and other devices. These findings cannot establish accuracy on fixed CCTV or independently verified aggression cues.

45 tests passed. File hashes, the 26 unique held-out IDs, fit/development exclusions, first-warning counts, control time totals and three saved final states were checked.

[Results](outputs/redid26_cpu_20261217/study/results.json) · [Splits](outputs/redid26_cpu_20261217/study/plan.json) · [V1 replay](outputs/redid26_cpu_20261217/study/v1.json) · [Full refit](outputs/redid26_cpu_20261217/study/all26_research.pt)

To repeat with the prepared inputs from the project root in PowerShell

```powershell
Set-Location .\components\c3_aggression_detection
$python = '..\..\outputs\c3_cpu_runtime\python311\python.exe'
& $python -B -m src.redid26_study --out "outputs/redid26_cpu_20261217/repeat_$(Get-Date -Format yyyyMMdd_HHmmss)"
& $python -B -m unittest discover -s tests -p 'test_redid26.py'
```
