# Component 03 | Normal-only UCF-Crime pilot | 17 December 2026

**Decision** Do not promote. All four eligible fight clips were silent. The target of recall above 13.33% with fewer than 2.29 false alarms per hour was not achieved.

| Evaluation | Result |
|---|---:|
| First warning 1–3 seconds before published segment start | 0/4 (0%) |
| False alarms on 20 normal recordings | 0 in 768.27 seconds |
| Observed false alarms/hour | 0.00 |

The exposure was only 12 minutes 48 seconds. Under a constant Poisson assumption, the one-sided 95% upper limit is 14.04 alarms/hour. This sample cannot establish the requested rate. Four positives give 25 percentage points per event. The published time is an anomaly segment boundary, not verified physical contact. No manual annotations were added.

## Data and independence

[UCF project](https://www.crcv.ucf.edu/projects/real-world/) · [Video mirror and split files](https://huggingface.co/datasets/AllenXeon/ucf_crime/tree/84441ac4fa14521ff8cf2373b53eb0894c3ecd3d) · [Temporal test labels](https://huggingface.co/datasets/AllenXeon/ucf_crime/blob/84441ac4fa14521ff8cf2373b53eb0894c3ecd3d/UCF_Crimes-Train-Test-Split/Temporal_Anomaly_Annotation_for_Testing_Videos.txt)

The original deterministic roster held 93 proposed files. To bound downloads before model fitting, normal files were restricted to a manifest size of at most 12,500 KiB. Two previously downloaded files outside the final selection were left unused. This selection favours smaller files. All 44 selected files matched SHA-256 hashes at the pinned revision, with no exact duplicates. The original anomaly split was preserved. One of five fight clips, Fighting018, had only 80 frames at 30 fps before onset and was excluded before scoring. No claim about near-duplicate recordings across datasets is made.

Three denoising autoencoders were trained from scratch on local CPU using 12 UCF normal training videos. Seven other normal training videos served as development data. No UBI or XD labels, prior weights or positive annotations were used to train the model. Published fight intervals were used for evaluation only. A saved checkpoint was reloaded, counts independently verified and 40 tests passed. The default model and dashboard were unchanged. The earlier XD figures are not directly comparable.

[Selected files](data/ucf_pilot_20261217/pilot.json) · [Frozen experiment](outputs/ucf_normal_20261217/freeze.json) · [Results](outputs/ucf_normal_20261217/results.json)

Repeat locally from the project root in PowerShell

```powershell
Set-Location .\components\c3_aggression_detection
& ..\..\outputs\c3_cpu_runtime\python311\python.exe -B -m src.ucf_normal_pilot --out "outputs/ucf_repeat_$(Get-Date -Format yyyyMMdd_HHmmss)"
```
