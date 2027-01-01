# Re-DID | Matched training comparison

**Retain V1.** The matched kernel achieved one more timely first warning than V1, with 29 additional false alarms. It missed both research targets.

| Model | First warnings 1–3 seconds before contact | Recall | Too early | Silent | False alarms | Per hour |
|---|---:|---:|---:|---:|---:|---:|
| V1, archived | 1/26 | 3.85% | 8 | 17 | 0 | 0.00 |
| Original kernel, archived | 3/26 | 11.54% | 15 | 8 | 53 | 240.59 |
| Kernel with V1 training data, new | 2/26 | 7.69% | 14 | 10 | 29 | 131.64 |

Each of five CPU fits matched V1's training and development IDs, provisional annotation rows, training sample counts and feature receipts. Provisional labels remained separate from the publisher's first-contact evaluation. The V1 and original kernel outcomes were recounted from saved runs. All methods used the same held-out fights and controls. The original kernel used different training data and selection, so the reduction of 24 false alarms cannot be attributed solely to the added data.

The main comparison counted each of the 18 controls once over 793.05 seconds. Nine new false alarms came from two Re-DID dancing controls and 20 from 16 CUHK Avenue recordings. Repeating the complete control set in each fold gave a mean rate of 99.87/hour for the new candidate, without increasing independent exposure. This repeatedly studied cohort is exploratory. No manual annotations, deployment changes or locked UBI test footage were used. 44 tests passed.

[Comparison](outputs/redid26_cpu_20261217/matched_kernel_cv/comparison.json) · [Fold and checkpoint audit](outputs/redid26_cpu_20261217/matched_kernel_cv/protocol.json)

Repeat from the repository root in PowerShell

```powershell
Set-Location .\components\c3_aggression_detection
& ..\..\outputs\c3_cpu_runtime\python311\python.exe -B -m src.redid26_matched_cv --out "outputs/redid26_cpu_20261217/matched_$(Get-Date -Format yyyyMMdd_HHmmss)"
```
