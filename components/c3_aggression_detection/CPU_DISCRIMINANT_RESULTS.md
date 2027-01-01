# Component 03 | 16 December 2026 | Offline comparison

Neither target was met jointly. Keep the existing default. The new study used the existing UBI weak labels and no manual annotations. First physical contact was not independently verified.

## Reservoir replay

| Split | Timely | Too early | Late | Silent | Mean within-recording rank | Eligible for rank |
|---|---:|---:|---:|---:|---:|---:|
| Fit | 1/63 | 4 | 2 | 56 | 0.543 | 59 |
| Development | 2/26 | 4 | 0 | 20 | 0.547 | 26 |
| Comparison | 0/15 | 1 | 1 | 13 | 0.473 | 14 |

The existing paired ranking statistic was near chance even on fit data. This is consistent with weak separation across time within recordings. Poor training recall also makes overfitting alone an insufficient explanation. These observations do not isolate annotation error, representation limits or sample variation. [CPU replay](outputs/raw_trial_cpu_v1/discriminant_v1/reservoir_audit.json)

## New experiment

Regularized discriminant analysis was fit on 535 recordings. Nine variants were compared using only 195 development recordings. Development yielded 1/26 timely events and zero alarms on 169 controls. The selected model was saved before comparison. No changes to the locked split, dashboard or defaults.

| Model | First warning 1–3 s before segment start | Recall | False alarms | Observed per hour |
|---|---:|---:|---:|---:|
| V1 (archived) | 0/15 | 0% | 2 | 2.29 |
| Crossfit (archived) | 2/15 | 13.33% | 14 | 16.03 |
| Reservoir (replayed) | 0/15 | 0% | 0 | 0 |
| Discriminant | 0/15 | 0% | 0 | 0 |

One first warning was too early and 14 recordings had none. The 60 controls total 3,144 seconds. Zero observed alarms in under an hour cannot establish a population rate below 2.29/h. This cohort was previously examined, so the comparison is exploratory. The archived V1 and Crossfit rosters and counts matched. Saved weights reproduced the results and 17 tests passed.

[Development](outputs/raw_trial_cpu_v1/discriminant_v1/development.json) · [Comparison](outputs/raw_trial_cpu_v1/discriminant_v1/comparison.json)

From the repository root in PowerShell

```powershell
Set-Location .\components\c3_aggression_detection
$python = '..\..\outputs\c3_cpu_runtime\python311\python.exe'
& $python -B -m src.cpu_discriminant_study --out "outputs/raw_trial_cpu_v1/discriminant_$(Get-Date -Format yyyyMMdd_HHmmss)"
foreach ($pattern in 'test_cpu_*study.py','test_cpu_sequence_benchmark.py','test_raw*.py') {
    & $python -B -m unittest discover -s tests -p $pattern
}
```
