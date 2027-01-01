# Offline CPU comparison · 13 December 2026

Neither experiment met both objectives. Keep existing defaults unchanged.

The two runs reused the V1 and crossfit checkpoints. There was no new training, manual labelling or locked test access. Development comprised 18 eligible weak events and 96 seconds of controls. The second trial was motivated by the first trial's failure. Choices within each run were selected on development inputs. This is exploratory, since these evaluation recordings have been examined repeatedly.

| UBI run | First warnings 1–3 s before publisher onset | Recall | Alarms in 3,144 s | Observed per hour |
|---|---:|---:|---:|---:|
| V1 | 0/15 | 0% | 2 | 2.29 |
| Crossfit | 2/15 | 13.33% | 14 | 16.03 |
| Trial A | 0/15 | 0% | 40 | 45.80 |
| Trial B | 0/15 | 0% | 1 | 1.15 |

The combined target required at least three timely hits and at most one control alarm. Trial B achieved the control count only. One fewer alarm than V1 over 52 minutes 24 seconds is insufficient evidence of a persistent reduction. UBI event times are weak proxies and cannot establish first physical contact lead time.

| Additional diagnostic | Trial A first hits | Trial B first hits | Trial A / B control alarms |
|---|---:|---:|---:|
| CAVIAR excerpts | 3/4 | 0/4 | 2 / 0 |
| BEHAVE excerpts | 1/6 | 0/6 | 5 / 0 |
| RWF controls | — | — | 3 / 0 |
| Dancing controls | — | — | 0 / 0 |

These datasets use different endpoints and are not pooled. The comparisons reproduced saved baseline results and checked matched source lists. Independent recounts confirmed timing and control exposure for all 75 UBI records in each run. Three existing crossfit tests passed.

Saved outputs are in outputs/paired_budget_v1/comparison.json and outputs/paired_budget_strict_v1/comparison.json.
