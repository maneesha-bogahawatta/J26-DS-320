# UBI-Fights early-warning experiment

Run on 8 December 2026. The experimental onset head produced fewer off-target
notifications than the current model across the replayed validation clips.
Both models warned on the same one of 13 eligible fight contexts in the
1–3 second target interval. The current model remains the dashboard default.

## Data and model

Existing UBI-Fights intervals supply each recording's first annotated fight
start. Fitting uses valid trailing pose windows with 1–3 seconds of lead,
with a 0.1-second buffer around the target boundaries. Earlier windows and
no-fight windows with sufficient follow-up supply negative examples. The
candidate skips the last second before onset and post-onset time during fitting.
One fight-named training source with an empty fight annotation was excluded.
All labels apply to publisher-annotated onset. First harmful contact and
pre-contact cues remain unverified.

The candidate learns a linear readout of 240 existing masked pose features
and the original ST-GCN onset logit. Training balances annotation classes
and accounts for repeated windows from each source group. A same-recording
ranking term compares earlier and near-onset evidence. The original
active-fight output is retained exactly.

Fitting used **115 training sources, 364 positive windows, 1,803 negative
windows and 41 sources for same-recording ranking**. The original fitting roles
were preserved. **31 other training sources** supplied internal development
decisions. Six settings were compared there using issued notifications, and
the selected candidate used an L2 penalty of 0.1, ranking weight of 0.5 and
research threshold of 0.77. Selection had two limits based on the current model
in development replay, one for all off-target notifications and another for
notifications in annotated no-fight clips. Model fitting, selection and
threshold selection used zero locked validation or locked test sources.
The threshold control applies the same selection rule to the current model
weights and selects 0.62. Repeating fitting for the control reproduced every
candidate tensor and its thresholds exactly.

## Validation results

The two cohorts reuse eight historic fight and eight historic no-fight contexts,
and add five fight and eight no-fight contexts from previously unused groups
relative to that historic cohort. Both models see identical windows, pose
quality rules and event confirmation. A hit is an **issued** research
notification between one and three seconds before annotated onset. Each eligible
fight context contributes at most one hit, including contexts with no usable
poses in the denominator. Off-target notifications include alerts outside the
required lead interval and those issued on no-fight clips.

| Cohort | Model | Timely warnings | Off-target notifications | No-fight notifications | Window AP | Window AUROC | Window F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Historic | Current | 0/8 | 7 | 3 | 0.245 | 0.545 | 0.139 |
| Historic | Threshold control | 0/8 | 6 | 2 | 0.245 | 0.545 | 0.044 |
| Historic | Candidate | 0/8 | 4 | 3 | 0.198 | 0.450 | 0.044 |
| Additional | Current | 1/5 | 11 | 6 | 0.187 | 0.604 | 0.250 |
| Additional | Threshold control | 1/5 | 9 | 5 | 0.187 | 0.604 | 0.196 |
| Additional | Candidate | 1/5 | 6 | 2 | 0.204 | 0.667 | 0.239 |

Across both cohorts, off-target notifications were 18 for the current policy,
15 with threshold tuning alone, and 10 for the candidate. No-fight notifications
were 9, 7 and 5 respectively. All three warned on the same one of 13 eligible
fight contexts. On that event, the current model and threshold control warned
2.87 seconds before onset, and the candidate warned 1.67 seconds before onset.
Pose coverage was 421/640
decisions in the historic cohort and 325/520 in the additional cohort for both
models. The maximum difference in active-fight scores was exactly zero.

These are short, selected validation contexts and overlapping score windows.
The results support a descriptive reduction in off-target notifications at the
same timely recall for this replay. They provide limited precision about future
performance and do not establish alerts per hour for a real deployment. Recorded
replay measures lead against the source timeline. Live alert delivery includes
video processing latency and needs a separate measurement.

The C3 and backend integration suite passed 300 tests and 65 subtests. The
candidate also loaded through the standard prediction command and generated an
annotated H.264 replay with the 1–3-second score label.

## Reproduce the comparison in PowerShell

Run from Component 03. The existing local pose weights and data are used.

```powershell
Set-Location 'C:\Users\Kulanjana\Downloads\J26-DS-320\components\c3_aggression_detection'
$c3python = '..\..\.venv\Scripts\python.exe'
$run = 'outputs/early_onset_ubi_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
& $c3python -B -m src.early_onset_cohort --out-dir "$run/fresh_validation"
& $c3python -B -m src.early_onset_experiment fit --out-dir "$run/fit"
& $c3python -B -m src.early_onset_experiment compare --candidate "$run/fit/candidate.pt" --threshold-control "$run/fit/threshold_control.pt" --out-dir "$run/historic"
& $c3python -B -m src.early_onset_experiment compare --candidate "$run/fit/candidate.pt" --threshold-control "$run/fit/threshold_control.pt" --val-index "$run/fresh_validation/val_index.json" --out-dir "$run/additional"
& $c3python -B -m src.predict_advanced --video-id f_138_0_0_0_0 --index "$run/fresh_validation/val_index.json" --checkpoint "$run/fit/candidate.pt" --research-alerts --render --out-dir "$run/example"
```
