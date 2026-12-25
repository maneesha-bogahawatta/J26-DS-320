# Component 03 | CPU metric learning study | 17 December 2026

**Decision** Keep the existing default. No recall gain and no reduction in total false alarms relative to MixStyle.

## MixStyle audit

Saved weights reproduced the archived XD summary. Only one of 63 positive fit clips received a timely warning and 62 received none. All 26 development and 22 external positives received none. The within-recording ranking statistic averaged 0.597 on 59 eligible fit clips, 0.510 on 26 development clips and 0.621 on 22 XD clips. This is a ranking statistic, not recall. Weak training performance and near-chance development ranking show that the problem was present before changing datasets. The plain comparator also missed all development and external events. These observations cannot isolate a single cause or establish physical contact timing.

## New comparison

Nine fresh CPU fits used 535 UBI training recordings, three prototype configurations and three seeds. All configurations missed 26/26 positive development recordings. Selection used only the 195 UBI development examples. The external run reloaded saved weights. No fresh manual annotations, locked UBI footage or dashboard changes.

| Model | Timely first warnings | False alarms | Per hour | Affected controls |
|---|---:|---:|---:|---:|
| LightGBM | 1/22 | 2,137 | 294.58 | 113/117 |
| MixStyle | 0/22 | 11 | 1.52 | 2/117 |
| Prototype network | 0/22 | 11 | 1.52 | 10/117 |

All 22 positive XD clips were silent for the new model. The same total number of false alarms affected five times as many control recordings. The previously examined XD cohort contains 26,116.21 control seconds. To meet both requested point estimates on this cohort would require at least 3 timely events and at most 16 false alarms. These are segment-start proxies. Verified pre-contact performance remains unknown. No further selection was performed on XD.

37 tests passed. Independent recounts matched the new summary. [MixStyle replay](outputs/style_recount_20261217.json) · [Development](outputs/xd_prototype_20261217/freeze.json) · [External results](outputs/xd_prototype_20261217/comparison.json)

From the repository root in PowerShell

```powershell
Set-Location .\components\c3_aggression_detection
$python = '..\..\outputs\c3_cpu_runtime\python311\python.exe'
& $python -B -m src.xd_style_recount
& $python -B -m src.xd_prototype_study --out "outputs/prototype_repeat_$(Get-Date -Format yyyyMMdd_HHmmss)"
```
