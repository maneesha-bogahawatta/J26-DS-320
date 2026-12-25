# Re-DID 26 | Paired CPU study

The hybrid candidate did not meet both goals. Retain V1. No deployed checkpoint changed.

| Model | First warning 1–3 s before contact | Recall | Control alarms | Alarms/h |
|---|---:|---:|---:|---:|
| V1 | 1/26 | 3.85% | 0 | 0.00 |
| Matched Kernel | 2/26 | 7.69% | 29 | 131.64 |
| Hybrid ridge | 1/26 | 3.85% | 0 | 0.00 |

The five held-out folds contributed 0/6, 0/5, 0/5, 0/5 and 1/5 timely first warnings. Six first warnings were premature and 19 recordings had none before contact. The one timely result falls within one frame of a scoring boundary. With a one-frame margin, hybrid scores 0/26 and V1 scores 1/26.

The same 18 controls contributed 793.05 seconds once each. Zero observed alarms gives a one-sided 95% Poisson upper bound of about 13.6/h under a constant-rate assumption. The sample cannot establish a population rate below 2.29/h. At least 79 minutes of representative independent footage with zero alarms would be needed under that assumption.

Five new CPU fits used existing annotations and provisional training data. Fold membership, provisional labels, sample counts and source manifests were checked against V1. Archived V1 and Matched results were recounted on the same roster. The cohort has been examined before, so this is exploratory. No new manual labels or locked test tuning. A recall above 13.33% requires at least 4/26 timely first warnings.

## Reproduce from the repository root in PowerShell

```powershell
Set-Location components/c3_aggression_detection
$out = "outputs/redid26_cpu_20261217/hybrid_$(Get-Date -Format yyyyMMdd_HHmmss)"
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.redid26_hybrid_cv --out $out
```

The original run is in outputs/redid26_cpu_20261217/hybrid_cv. The targeted regression suite passed 46 tests.
