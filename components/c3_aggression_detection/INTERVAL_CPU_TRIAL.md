# V5 CPU comparison · 13 December 2026

Retain V1 as the experimental reference. V5 failed to improve first-warning recall and had more control alarms. No default checkpoint was changed.

The offline time-series study drew on [SelF-Rocket (2026)](https://link.springer.com/article/10.1007/s10618-026-01269-w) and [QUANT (2024)](https://link.springer.com/article/10.1007/s10618-024-01036-9). This is an adaptation. The papers report general time-series benchmarks and provide no validation for this specific application.

Six configurations were screened on development data. Training used the same provisional data as V1 (79 positive and 769 negative windows). The paired comparison checked matching source rosters, replay manifests and provisional annotations. No new human labels, independent recordings or locked test footage were used.

| Measure | V1 | V5 |
|---|---:|---:|
| Development first hits | 2/4 | 2/4 |
| Full-recording first hits 1–3 s before contact | 1/6 | 0/6 |
| Premature / late | 4 / 1 | 4 / 2 |
| Any timely alarm including repeats | 3/6 | 3/6 |
| Original weak controls (1,200 s) | 0 | 0 |
| Additional weak controls (704 s + 112 s) | 0 | 4 |
| Combined observed control alarms/hour | 0 | 7.14 |
| Separate dancing controls, alarm count | 0 | 1 |

Four alarms over 2,016 seconds give 7.14 per hour. Dancing footage is excluded from this denominator. Neither model had a timely first warning on the separate short-history recording or weak-onset example. The six main recordings have been reused across experiments and a single recording accounts for the entire recall difference. Zero observed alarms is not proof of a zero underlying rate.

A fixed-seed CPU repeat reproduced the complete V5 paired record including the checkpoint digest. Four unit tests passed. This establishes repeatability on these inputs only.

Saved results are in outputs/provisional_cpu_trial_v5/paired.json and outputs/provisional_cpu_trial_v5_repeat/paired.json.
