# CPU sequence benchmark | 13 December 2026

**Decision**  Keep the existing default. The selected model was silent across the entire comparison. Its zero observed false alarms do not establish useful performance.

Three new neural model families were trained from random initialization on the local CPU, with three seeds each (103, 211, 307). The 535 fit recordings used existing weak UBI labels. No new manual labels or previous weights were used. The locked test footage was excluded. Publisher segment times are proxies for onset and cannot verify physical contact.

Development used 26 positive recordings and 169 controls. GRU and attention each recorded 0/26 timely first warnings. Pool recorded 1/26 (3.85%). Each recorded zero false alarms on development. Only Pool advanced to the comparison. The selection and checkpoint were saved before loading the evaluation samples.

| Paired comparison | Timely first warnings, 1–3 s | Recall | False alarms | Observed per hour |
|---|---:|---:|---:|---:|
| V1, archived | 0/15 | 0% | 2 | 2.29 |
| Crossfit, archived | 2/15 | 13.33% | 14 | 16.03 |
| Pool, new | 0/15 | 0% | 0 | 0 |

Reference counts were recomputed from archived records and checked against their summaries. Recording IDs, intervals and proxy times matched. The 60 control excerpts total 3,144 seconds. This previously examined cohort is exploratory. The target requires at least 3/15 timely events and at most one false alarm to beat both reference values using unrounded rates. The new model misses the recall target.

Ten tests passed across the sequence and raw trial suites. Results and research weights reside in `outputs/raw_trial_cpu_v1/sequence_v1/`. No dashboard changes or model promotion.

To reproduce from the project root with a new output directory, run in PowerShell

```powershell
Set-Location .\components\c3_aggression_detection
$python = '..\..\outputs\c3_cpu_runtime\python311\python.exe'
& $python -B -m src.cpu_sequence_benchmark --out "outputs/raw_trial_cpu_v1/repeat_$(Get-Date -Format yyyyMMdd_HHmmss)"
& $python -B -m unittest discover -s tests -p test_cpu_sequence_benchmark.py
& $python -B -m unittest discover -s tests -p 'test_raw*.py'
```
