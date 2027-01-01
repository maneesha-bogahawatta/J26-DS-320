# Re-DID paired CPU experiment

The new MLP ensemble missed the joint target. Keep V1 unchanged. The cohort has been used repeatedly, so these results are exploratory.

| Five-fold results | Timely first warnings | Recall | Premature | Silent | Control alarms | Alarms/hour |
|---|---:|---:|---:|---:|---:|---:|
| V1 | 1/26 | 3.85% | 8 | 17 | 0 | 0 |
| Matched Kernel | 2/26 | 7.69% | 14 | 10 | 29 | 131.64 |
| Hybrid | 1/26 | 3.85% | 6 | 19 | 0 | 0 |
| MLP ensemble | 0/26 | 0% | 3 | 23 | 0 | 0 |

Hybrid lost both Matched successes. One became premature and one silent. A different premature case became timely. The net difference is one video, or 3.85 percentage points. No individual modelling choice can be identified as causal from this comparison. The paired counts show no consistent improvement. Hybrid's sole success falls within one frame of the scoring boundary.

The new candidate used five CPU fits, the existing provisional training labels and the same development and evaluation partitions. No new manual annotations. Archived reference records were recounted. At least four timely first warnings are needed to exceed 13.33%. The 18 controls contributed 793.05 seconds. Even zero alarms has a one-sided 95% Poisson upper bound of 13.6/hour assuming a constant rate. The 2.29/hour target remains unverified.

48 targeted tests passed. No default checkpoint was replaced.

## PowerShell from repository root

```powershell
Set-Location components/c3_aggression_detection
$python = "../../outputs/c3_cpu_runtime/python311/python.exe"
& $python -B -m src.redid26_paired_audit
& $python -B -m src.redid26_mlp_cv --out "outputs/redid26_cpu_20261217/mlp_$(Get-Date -Format yyyyMMdd_HHmmss)"
```

The audit reads the archived mlp_cv run. Each new training run writes to a separate folder.
