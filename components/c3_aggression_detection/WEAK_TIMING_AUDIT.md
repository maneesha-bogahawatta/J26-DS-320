# Weak timing study · 13 December 2026

**Decision.** Keep the full training roster. The timing study did not establish a reliable early-warning improvement. All exclusions and label shifts occurred in memory. No source annotations, default checkpoints or locked test footage were changed or used for tuning.

## Negative controls

The unchanged forest reproduced the original within-recording development rank of 0.531 on 26 recordings. The recording bootstrap 95% interval was 0.433–0.628. Ranking is a separate diagnostic from first-warning recall.

* In 99 training refits with timing labels rotated within each eligible recording, 3 reached or exceeded the original ranking score. The adjusted upper-tail fraction was 0.040. Counts and exclusion masks were preserved. Only 59 training recordings had both classes to rotate.
* In 10,000 control draws with development timing assignments rotated and predictions fixed, 2,584 reached or exceeded the observed score. The adjusted fraction was 0.258.

These answer different questions. The first compares training assignments, the second tests temporal alignment on development recordings. Both are exploratory because adjacent windows overlap, the recordings were already inspected and the shifts assume exchangeability. Neither establishes verified anticipation.

## Audit of time boundaries

All 89 positive fit/development timestamps matched the source annotation files within one frame. This checks time conversion only. Exactly 16/63 training and 8/26 development timestamps fell on positive multiples of 16 seconds. That observation alone does not establish an annotation defect.

The post-hoc sensitivity run omitted the 16 aligned training recordings. Development rank increased from 0.531 to 0.581, while timely first warnings decreased from 3/26 to 2/26. In 39 controls removing 16 random positive recordings, 5 equalled or exceeded that rank and 15 equalled or exceeded that hit count. No random removal run was selected for evaluation.

## Paired UBI results

| Run | First hits within 1–3 seconds | Recall | False alarms in 3,144 control seconds | Observed per hour |
|---|---:|---:|---:|---:|
| Archived V1 | 0/15 | 0% | 2 | 2.29 |
| Archived crossfit | 2/15 | 13.33% | 14 | 16.03 |
| Original forest | 0/15 | 0% | 0 | 0 |
| Sensitivity run | 0/15 | 0% | 0 | 0 |

Four first warnings were premature, two were late and nine recordings were silent. All 75 video IDs and time ranges matched the archived forest comparison. These are previously examined weak UBI segment starts, not verified first physical contacts. Zero observed alarms in this exposure has a one-sided 95% Poisson upper bound of 3.43/hour.

Three unit tests passed. Saved evidence under outputs/raw_trial_cpu_v1/timing_audit includes results.json, clock_sensitivity.json, size_controls.json and comparison.json.
