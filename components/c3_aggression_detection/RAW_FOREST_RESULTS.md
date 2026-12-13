# CPU experiment and generalization audit

13 December 2026. No trial met both objectives. Keep the reference models unchanged.

## Why the two previous runs failed

Both neural networks were trained again from random initializations. Their selected development results were reproduced. Across 71 settings per model, neither achieved a timely first warning with at most one control alarm in 2,704 seconds of development controls. Even without that constraint the best development counts were only 1/26 and 3/26. The results point to weak generalization.

The diagnostic below measures how often a weak positive window outranked an earlier negative window from the same recording. Ties count half. Results are averaged by source over 59 training and 26 development recordings with both window types. Chance is 0.5. This is not accuracy or first-warning recall.

| Model | Training | Development |
|---|---:|---:|
| Temporal network | 0.679 | 0.447 |
| Spatial CNN | 0.991 | 0.507 |
| New randomized forest | 0.940 | 0.531 |

The spatial CNN and forest show particularly strong evidence of overfitting. The temporal network had weaker separation even on training data. Only 63 training recordings contained eligible positive events. The 300 positive windows overlap within those recordings. Published UBI onset times are weak proxies for first physical contact. These data do not isolate the contribution of label noise.

## Paired UBI evaluation

The forest was fitted from scratch using the existing raw frame samples. No new human reviews, learned input caches or pretrained checkpoints were used. All three fresh fits ran with torch.load blocked. The development result was 3/26 with zero control alarms. Evaluation used the same 75 recordings and time ranges as the archived comparisons.

| Model | Timely first warnings | Recall | False alarms in 52 min 24 s | Observed alarms/hour |
|---|---:|---:|---:|---:|
| V1 | 0/15 | 0% | 2 | 2.29 |
| Crossfit | 2/15 | 13.33% | 14 | 16.03 |
| Temporal | 0/15 | 0% | 0 | 0 |
| Spatial | 0/15 | 0% | 0 | 0 |
| Randomized forest | 0/15 | 0% | 0 | 0 |

The new trial had three premature, one late and eleven silent events. Premature warnings in event recordings are reported separately from control alarms. Zero observed control alarms has a one-sided 95% Poisson upper bound of 3.43/hour. This cannot establish a true rate below 2.29/hour. The evaluation sources have been examined previously. No locked test media were opened.

Seven unit tests passed. Saved files are in outputs/raw_trial_cpu_v1/forest, including comparison.json, development.json, generalization.json and forest.json.
