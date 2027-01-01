# Re-DID | Five-fold CPU comparison | 17 December 2026

**Keep V1 unchanged.** Both new experiments recorded zero timely first warnings. The lower false alarm count does not establish better overall performance.

| Run | First warnings 1–3 s before publisher contact | Recall | Earlier | Silent | Alarms | Alarms/hour |
|---|---:|---:|---:|---:|---:|---:|
| V1 | 1/26 | 3.85% | 8 | 17 | 0 | 0.00 |
| Original kernel | 3/26 | 11.54% | 15 | 8 | 53 | 240.59 |
| Original kernel with additional normal data | 0/26 | 0% | 6 | 20 | 0 | 0.00 |
| Balanced kernel | 0/26 | 0% | 1 | 25 | 0 | 0.00 |

Each recording contributed once. The same 26 Re-DID fights, five splits and 18 allocated controls were used in each row. The two reference rows were recounted from saved runs. The new experiments used 23 additional UBI training-partition normal recordings for fitting and seven for development. No new manual labels, locked UBI footage or model promotion. The data-only run was a follow-up comparison. Neither experiment used held-out controls for selection.

The normal recordings totalled 793.05 seconds. A separate check replayed all controls in every fold. The mean rates were 0.00/h for V1, 223.34/h for the original kernel, 2.72/h with additional normal data alone and 0.00/h for the balanced kernel. Repeated views do not increase independent exposure. Even zero alarms in 793 seconds gives an upper one-sided 95% Poisson bound of 13.60/h under a constant rate assumption.

The requested recall would require at least four timely first warnings. The previous kernel missed the joint target and neither new experiment met it. The recordings are previously examined [Re-DID](https://loki.disi.unitn.it/~ReDID/) clips with interaction contact boundaries. Results do not verify generalization to fixed CCTV. 41 tests passed, including partition checks and independent recounts.

[Balanced run](outputs/redid26_cpu_20261217/balanced_cv/comparison.json) · [Data-only run](outputs/redid26_cpu_20261217/kernel_extra_cv/comparison.json) · [V1](outputs/redid26_cpu_20261217/v1_cv/comparison.json)

Repeat from the project root in PowerShell

```powershell
Set-Location .\components\c3_aggression_detection
$python = '..\..\outputs\c3_cpu_runtime\python311\python.exe'
$run = Get-Date -Format yyyyMMdd_HHmmss
& $python -B -m src.redid26_balanced_cv --out "outputs/balanced_$run"
& $python -B -m src.redid26_balanced_cv --data-only --out "outputs/extra_$run"
```
