# Component 03 · Dataset supervision and overfitting audit

13 December 2026. Retain the existing reference. Neither joint performance target was achieved. The CPU experiment reused the original randomized forest code, seeds and unlearned frame samples. No pretrained model, new manual labels or locked test media were used.

## What changed

The experiment compared the original weak labels with three training-data variants. Grouping reduced repeated contributions from the same recordings. The uncertainty variant omitted examples with ambiguous timing. Combining both produced byte-identical training targets to grouping alone and counts as a duplicate. The same 535 fit, 195 development and 75 evaluation recordings were retained. All five cross-validation folds separated source groups.

| Training data | Positive / negative windows | Training rank | Five-fold held-out rank | Development rank | Timely development first warnings |
|---|---:|---:|---:|---:|---:|
| Original | 300 / 9,215 | .940 | .532 | .531 | 3/26 |
| Grouped | 63 / 2,559 | .657 | .546 | .488 | 1/26 |
| Uncertain timing omitted | 188 / 9,204 | .840 | .503 | .503 | 2/26 |

Ranking measures ordering of weak positive and earlier negative examples within a recording. Chance is .5. Training and cross-validation means cover 59 eligible recordings, development covers 26. The smaller train-to-development gap was mostly a reduction in training performance. Across 10,000 paired source bootstrap samples, the 95% intervals for development rank change were −.119 to +.029 for grouping and −.090 to +.028 for the uncertainty variant. Neither showed clear improvement. The intervals describe development data only.

## Paired evaluation

The strongest new variant on development omitted ambiguous examples. It still underperformed the original on development. Only this new variant was evaluated against the archived references. All used the same 15 UBI weak onsets and 60 controls (52 min 24 s).

| Model | Timely first warnings | Recall | Control alarms | Observed per hour |
|---|---:|---:|---:|---:|
| V1 | 0/15 | 0% | 2 | 2.29 |
| Crossfit | 2/15 | 13.33% | 14 | 16.03 |
| Original forest | 0/15 | 0% | 0 | 0 |
| Forest with revised labels | 0/15 | 0% | 0 | 0 |

Two warnings were premature, one was late and twelve events were silent. At least three timely first warnings and no more than one control alarm were required. Zero observed control alarms gives a 95% one-sided Poisson upper bound of 3.43/hour. The UBI annotations refer to segment starts. First physical contact and visible precursor timing remain unverified. The evaluation recordings have been examined before.

Three automated checks passed for source grouping, preserving the original labels and ambiguous timing. The independent audit reproduced development ranking scores and checked duplicate target files. Artifacts are in outputs/raw_trial_cpu_v1/supervision.
