# Component 03 · CPU research comparison · 13 December 2026

Neither experimental model exceeded V1. No checkpoint was promoted. No new manual annotations, footage or locked test media were used.

| Version | Development first hits | Full recording first hits (1–3 s) | Premature / late / silent | Control alarms in 33 min 36 s |
|---|---:|---:|---:|---:|
| V1 reference | 2/4 | 1/6 | 4 / 1 / 0 | 0 |
| V3 neural ensemble | 0/4 | 0/6 | 0 / 0 / 6 | 0 |
| V4 kernel experiment | 1/4 | 0/6 | 3 / 2 / 1 | 0 |

V3 abstained throughout. Its zero false alarms do not demonstrate useful performance. V4 screened 24 configurations on only four development events. Near ties in development timing differed at floating point precision, so the selected configuration should not be treated as uniquely superior. The six full recordings are reused exploratory data. One event accounts for the entire difference between V1 and each candidate. The separate short-history recording and the weak UBI onset recording had no timely first warning in any version.

All versions used identical provisional annotation files and source splits, with 79 positive and 769 negative training windows. Weak controls totalled 2,016 seconds per model. With zero observed alarms a one-sided 95% constant-rate Poisson upper bound is 5.35 alarms/hour. The sample does not establish deployment reliability.

Three existing pilot tests passed by direct invocation. Checked label equality, source rosters, replay manifests and control exposure. Paired outputs are in outputs/provisional_cpu_trial_v3/paired.json and outputs/provisional_cpu_trial_v4/paired.json.

To repeat once from the component folder in PowerShell using separate output directories

~~~powershell
& ..\..\outputs\c3_cpu_runtime\python311\python.exe -B -m src.provisional_neural_trial --version v3_repeat
& ..\..\outputs\c3_cpu_runtime\python311\python.exe -B -m src.provisional_kernel_trial --repeat
~~~
