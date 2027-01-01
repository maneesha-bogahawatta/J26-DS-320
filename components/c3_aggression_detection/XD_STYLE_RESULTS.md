# Component 03 | Cross-dataset study | 17 December 2026

**Decision** Retain the current default. The new candidate missed every positive. Its lower false alarm count does not demonstrate better generalization.

## Why the LightGBM result changed

On UBI development, 169 normal excerpts of 16 seconds each had zero false alarms. On XD, 113 of 117 controls had alarms. The five largest alarm counts totalled 450 of 2,137 (21.1%). Among the 116 XD controls long enough for a 16-second comparison, the first 16 seconds already contained 122 alarms across 84 recordings (236.64/h). Duration alone cannot explain the gap.

An independent dataset-membership check used five recording-level folds on the 285 normal excerpts. AUROC was 0.9737 for distinguishing the two datasets. This supports a substantial distribution difference. It does not identify a specific cause or measure fight recognition. UBI excerpts came from recording centres and XD excerpts from beginnings. Source selection and recording conditions remain confounded. The audit did not participate in training or selection.

## Matched CPU comparison

Six fits, three matched seeds each for a plain neural comparator and MixStyle. Both used 535 UBI training and 195 development recordings, with 0/26 timely development hits. Saved models were reloaded for evaluation. No new manual labels. XD was previously examined and excluded from fitting and selection. The same 22 positive and 117 normal XD recordings were used for all three rows. Segment starts are proxies for first contact.

| Model | Timely first warnings | Recall | False alarms over 7.25 h | Per hour |
|---|---:|---:|---:|---:|
| LightGBM, recounted | 1/22 | 4.55% | 2,137 | 294.58 |
| Plain neural model | 0/22 | 0% | 0 | 0 |
| MixStyle | 0/22 | 0% | 11 | 1.52 |

MixStyle's 11 alarms occurred on two normal recordings. Both new models were silent on all 22 positive recordings. The matched comparison gives no evidence of benefit from MixStyle. The 1.52/h figure is an observed sample rate only. Independent recounts agreed. 33 tests passed.

[Outcomes](outputs/xd_style_20261217/results.json) · [Development](outputs/xd_style_20261217/freeze.json) · [Dataset audit](outputs/xd_style_20261217/shift.json)

Repeat from the repository root using PowerShell

```powershell
Set-Location .\components\c3_aggression_detection
$python = '..\..\outputs\c3_cpu_runtime\python311\python.exe'
& $python -B -m src.xd_style_study --out "outputs/style_repeat_$(Get-Date -Format yyyyMMdd_HHmmss)"
& $python -B -m src.xd_control_shift
```
