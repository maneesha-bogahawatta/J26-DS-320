# Component 03 | Is the evidence specific to the proposed warning interval?

13 December 2026 · Exploratory UBI-Fights study on local CPU

## Question and research gap

Can differences between recordings be attributed to the proposed time interval once an earlier interval in those same recordings is considered? The team needs first-warning timing and false alarms per hour on continuous footage. Classifying a selected clip answers a different question.

* [Ganesh, August 2026, preprint](https://arxiv.org/abs/2608.27879) reports pre-event separation and source artifacts in UCF-Crime and XD-Violence. This motivates checking UBI separately. It does not establish that UBI has those artifacts.
* [Penchala et al., September 2026, preprint](https://arxiv.org/abs/2609.40014) study 443 selected normal and risky clips with source separation. Their clip accuracy cannot be converted to first-warning recall.
* [Gretton et al., JMLR 2012](https://jmlr.org/papers/v13/gretton12a.html) provide the kernel two-sample framework used here.

The proposed contribution is a paired timing control for this project. No claim of global priority is made. An earlier interval may itself contain relevant activity, so the study tests timing specificity only.

## Design

1. Reuse the existing split and hash-checked cached measurements. Use the publisher's first marked segment as a weak time reference. No new labels or reviewed contact times were created. Exclude the evaluation and locked test footage.
2. Use the existing 25-channel summaries averaged over each cached window. Compare windows ending 4.4 and 2.0 seconds before the reference with a maximum rounding error of 0.201 seconds. Control excerpts use their midpoint plus two seconds as an arbitrary reference. Average repeated samples per source group. Six fit rows lacked sufficient history. Fit reference statistics used 57 case and 452 control groups.
3. Measure group separation with biased squared maximum mean discrepancy (MMD²). Use a Gaussian kernel with standard deviations and median squared distance from fit data only. Permute whole source group labels 9,999 times with seed 2718. Apply Bonferroni correction within each family of three comparisons.
4. In an exploratory follow-up, require a third window ending 6.8 seconds before the same reference. Compare successive changes on identical groups. The paired contrast compares the group means of the difference between the two kernel embeddings. It is not a subtraction of the two MMD² values.

| Development comparison | Case / control groups | MMD² | Raw p | Adjusted p |
|---|---:|---:|---:|---:|
| Earlier window | 26 / 162 | .13701 | .0001 | .0003 |
| Later window | 26 / 162 | .11539 | .0002 | .0006 |
| Change | 26 / 162 | .07076 | .0016 | .0048 |
| Follow-up earlier change | 24 / 162 | .11359 | .0002 | .0006 |
| Follow-up later change | 24 / 162 | .07948 | .0016 | .0048 |
| Follow-up paired contrast | 24 / 162 | .06024 | .0864 | .2592 |

Both periods show differences between groups. The paired contrast is inconclusive. Limited groups, arbitrary control clocks, repeated development use and potential source differences limit interpretation. Permutation evidence assumes exchangeability under the null. Corrections do not cover prior project experiments. No evidence of equivalence or causality follows.

## Decision and validation plan

Keep the current model unchanged. This study produces aggregate statistics only. It did not train or evaluate a new alarm model. The [previous comparison](WEAK_TIMING_AUDIT.md) remains historical weak-label evidence.

For a separate confirmatory study, require independently timestamped first physical contact from an existing published source, complete recordings, and separate long controls. Freeze the protocol before seeing outcomes. Count each eligible event once. Report the fraction whose first warning leads contact by 1–3 seconds, early and late counts, misses, and false alarms per control hour. Report paired differences with recording-level intervals and the actual control hours. At zero false alarms, a one-sided 95% Poisson upper bound is −ln(.05) / hours. The prior 3,144 seconds give 3.43 per hour. Even with zero alarms, exceeding 78.49 minutes is needed for that bound to fall below 2.29 per hour under this assumption. Longer diverse controls are preferable.

## Reproduce from the repository root in PowerShell

```powershell
Set-Location .\components\c3_aggression_detection
$env:OPENBLAS_NUM_THREADS = '1'
& ..\..\outputs\c3_cpu_runtime\python311\python.exe -B -m src.paired_data_study
& ..\..\outputs\c3_cpu_runtime\python311\python.exe -B -m unittest discover -s tests -p test_paired_data_study.py -v
```

Five tests passed for clocks, tied results, reference scaling, source overlap and cancellation of identical changes.
