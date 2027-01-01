# Component 03 | Offline CPU study, 16 December 2026

Keep V1 unchanged. The reservoir model recorded fewer false alarms but no improvement in timely recall. No new annotations, locked test footage, existing weights or dashboard changes were used in training.

Existing UBI-Fights weak segment starts were used as proxies. They do not establish first physical contact. The source-separated plan contained 535 fit recordings and 195 development recordings. Three CPU runs (seeds 103, 211, 307) formed one ensemble. Development recorded 2/26 timely events and zero alarms on 169 controls. The development choice and weights were saved before evaluation.

| Previously examined comparison data | First warning 1–3 seconds before proxy | Recall | False alarms in 3,144 s | Per hour |
|---|---:|---:|---:|---:|
| V1 (archived) | 0/15 | 0% | 2 | 2.29 |
| Crossfit (archived) | 2/15 | 13.33% | 14 | 16.03 |
| Reservoir (new) | 0/15 | 0% | 0 | 0 |

The new model was early outside the interval once, late once and silent 13 times. All models used matched source IDs, time intervals and proxy times. The 60 controls provide less than an hour of exposure. Zero observed alarms cannot establish a zero population rate. This comparison is exploratory.

The saved CPU checkpoint reproduced the summary. All 13 reservoir, sequence and raw benchmark tests passed. [Results](outputs/raw_trial_cpu_v1/reservoir_v1/comparison.json) and [development record](outputs/raw_trial_cpu_v1/reservoir_v1/development.json).

From the repository root in PowerShell

```powershell
Set-Location .\components\c3_aggression_detection
$python = '..\..\outputs\c3_cpu_runtime\python311\python.exe'
& $python -B -m src.cpu_reservoir_study --out "outputs/raw_trial_cpu_v1/reservoir_$(Get-Date -Format yyyyMMdd_HHmmss)"
& $python -B -m unittest discover -s tests -p 'test_cpu_reservoir_study.py'
& $python -B -m unittest discover -s tests -p 'test_cpu_sequence_benchmark.py'
& $python -B -m unittest discover -s tests -p 'test_raw*.py'
```
