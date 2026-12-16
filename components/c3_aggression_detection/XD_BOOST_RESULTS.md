# Component 03 | CPU LightGBM comparison | 17 December 2026

The candidate missed both targets. Keep the default unchanged.

Nine CPU fits used 535 UBI recordings, three model configurations and three seeds. Selection on 195 UBI development recordings produced 3/26 timely first warnings (11.54%) and zero observed alarms in 2,704 control seconds. The selected ensemble was saved before XD replay. No new manual annotations, locked UBI test media or previous model weights were used.

| Model | Timely first warnings | Recall | False alarms | Alarms/hour |
|---|---:|---:|---:|---:|
| LightGBM | 1/22 | 4.55% | 2,137 | 294.58 |
| Reservoir | 2/22 | 9.09% | 784 | 108.07 |
| Neural ensemble | 0/22 | 0% | 14 | 1.93 |
| Nearest neighbour | 0/22 | 0% | 2,085 | 287.41 |

All four rows use the same previously examined XD online subset. The last three were recounted from archived records. The new run had 17 premature first warnings, one in range and four silent positives. Of 117 controls covering 26,116.21 seconds, 113 had at least one alarm. These results use published segment starts as proxies. They cannot establish performance before verified first contact. This is exploratory because the roster was previously examined.

The external evaluation reloaded the frozen model files. A second counting implementation agreed. 29 tests passed. LightGBM 4.6.0 and SciPy 1.17.0 were installed in a separate experiment directory.

[Development](outputs/xd_boost_20261217/freeze.json) · [External results](outputs/xd_boost_20261217/comparison.json)

Repeat from the project root in PowerShell

```powershell
Set-Location .\components\c3_aggression_detection
& ..\..\outputs\c3_cpu_runtime\python311\python.exe -B -m src.xd_boost_study --out "outputs/boost_repeat_$(Get-Date -Format yyyyMMdd_HHmmss)"
```
