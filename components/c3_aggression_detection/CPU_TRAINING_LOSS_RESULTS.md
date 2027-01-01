# CPU training-loss experiment — 9 December 2026

The selected training change improves internal UBI development recall from
1/18 to 3/18. On the repeated Re-DID diagnostic it still detects only 3/26
contacts 1–3 seconds early, matching the previous RGB candidate. Off-window
warnings increase from four to five. This does **not** justify replacing the
existing default checkpoint or claiming an improvement over the previous
experimental model. No manual annotations were added.

## Model and data changes

Reused the frozen V-JEPA 2.1 CPU128 embedding cache and the causal
recent-embedding / past-change / history-availability representation. The
1537-dimensional linear head is fitted locally on CPU; the encoder is frozen.
No new feature extraction or video download is required.

Five configurations were specified in `src/cpu_training_experiment.py` before
execution. They compare same-source temporal ranking, fitting-only hard-negative
weighting, their combination, and stronger L2 regularization. Mining weights
use a first-pass fitting model's negative scores: multiplier `1 + 3*p**2`.
Weights are then normalized within each source/negative-label stratum. This
preserves both source balance and total positive/negative weight. Positive
labels are unchanged. These weights are training priorities, not annotations.
The ranking term prefers mean near-onset scores above mean earlier scores
within the same fitting source.

Fitting uses 242 weak positive and 328 weak negative windows from the existing
115 fit contexts. Positives use the publisher UBI onset proxy 1–3 seconds in
the future; they are **not independently verified threatening-cue labels**.
There are 31 source-separated development contexts, of which 18 onset and
seven no-fight contexts qualify for the existing endpoint. Six other contexts
remain excluded by its prehistory eligibility rule. Fit and development
belong to different source groups within the locked training partition.

Selection maximizes development timed hits while remaining within the current
ST-GCN development budgets: at most two no-fight alarms and four off-window
warnings. Ties favor fewer no-fight alarms, then fewer off-window warnings.
Thresholds are chosen only on development. The selected checkpoint is written
before diagnostic replay. The locked UBI test set supplies no fitting, tuning
or evaluation examples.

| Fitting configuration | Threshold | Development hits / 18 | No-fight alarms | Off-window warnings |
|---|---:|---:|---:|---:|
| Existing history-mask head | 0.84 | 1 | 0 | 3 |
| Ranking, weight 0.1 | 0.85 | 1 | 0 | 3 |
| Hard-negative weighting, strength 3 | 0.82 | 2 | 0 | 4 |
| Hard-negative weighting + ranking | 0.83 | 2 | 0 | 4 |
| Above + L2 penalty 0.3 instead of 0.1 | **0.76** | **3** | **0** | **3** |

Current ST-GCN achieves 2/18 development hits, two no-fight alarms and four
off-window warnings. The selected configuration achieves 16.67% development
recall, compared with 5.56% for the previous RGB candidate and 11.11% for ST-GCN.
This is a selection result on a small development cohort, not independent
evidence of generalization.

## Frozen comparison

| Endpoint | Current ST-GCN | Previous RGB candidate | New training candidate |
|---|---:|---:|---:|
| Re-DID timely contacts | 0/26 | 3/26 | 3/26 |
| Re-DID 1–3 s warning recall | 0% | 11.54% | 11.54% |
| Off-window warnings on fight clips | 2 | 4 | 5 |
| No-fight alarms, 24 short controls / 192 s | 7 | 0 | 0 |
| No-fight alarms, 12 longer controls / 480 s | 8 | 0 | 0 |
| Observed no-fight false alarms/hour, combined | 80.36 | 0 | 0 |

The new candidate warns within the target interval on `pos_020_small`
(lead 1.62 s), `pos_025_small` (2.48 s), and `pos_029_small` (1.28 s).
It loses the previous `pos_017_small` hit and gains `pos_025_small`.
All three hits also pass the existing one-frame boundary sensitivity check.
No detections have been invented. Missing scores remain missed events in the
26-source recall denominator.

Re-DID contacts come from its publisher annotations. The 26 eligible clips
are the existing cohort with adequate pre-contact context. These recordings
and the UBI no-fight controls have been examined in prior experiments: this
is a **repeated diagnostic**, not an untouched external test.

The 36 no-fight controls total only 672 seconds (11 min 12 s). Zero observed
alarms on this exposure gives an approximate one-sided 95% Poisson upper
bound of 16.05 alarms/hour. It cannot establish a low operational false-alarm
rate. Off-window warnings are reported separately from alarms on no-fight
controls and must not be hidden by the zero-control-alarm result.

## Validation and preserved files

- Full Component 03, optional and shared-backend suite: **325 tests and 65
  subtests passed**; one existing Starlette/httpx deprecation warning.
- Regression coverage checks hard-negative emphasis without changing source
  mass, positive weights or gradients through mining predictions; invalid
  nonfinite mining scores are rejected.
- Repeated CPU fits reproduce development selection, predictions and all
  saved head tensors exactly. No random data augmentation is used.
- Existing default checkpoint SHA256 remains
  `954559460c10b85c25b532b5f7aa7d28edb141f38b308ebaeb199aca6c4d7820`.
- No dashboard, teammate component, dataset, annotation, pose cache or existing
  model was replaced. No commit or push was made.

Final artifacts: [development selection](outputs/cpu_training_loss_final_v1/development.json),
[diagnostic comparison](outputs/cpu_training_loss_final_v1/comparison.json),
[opt-in candidate](outputs/cpu_training_loss_final_v1/candidate.pt).
Earlier execution receipts are retained in `outputs/cpu_training_loss_v1` and
`outputs/cpu_training_loss_repeat_v1`.

## Exact PowerShell commands

```powershell
Set-Location 'C:\Users\Kulanjana\Downloads\J26-DS-320\components\c3_aggression_detection'
$runTag = Get-Date -Format yyyyMMdd_HHmmss
& ..\..\.venv\Scripts\python.exe -B -m src.cpu_training_experiment --manifest outputs/first_contact_full_v1/colab_bundle/gpu_inputs/benchmark.json --features outputs/first_contact_full_v1/cpu128_embeddings --control-manifest outputs/temporal_frozen_v1/long_controls_inputs/benchmark.json --control-features outputs/temporal_frozen_v1/long_controls_embeddings --out "outputs/cpu_training_loss_$runTag"
```

```powershell
Set-Location 'C:\Users\Kulanjana\Downloads\J26-DS-320'
$c3Project = Join-Path (Get-Location) 'components/c3_aggression_detection'
$env:PYTHONPATH = @((Join-Path $c3Project 'data/phase1_work/testdeps'), (Join-Path $c3Project 'data/dashboard_deps_v1'), $c3Project, (Join-Path $c3Project 'legacy'), (Join-Path (Get-Location) 'dashboard/backend')) -join ';'
& .\.venv\Scripts\python.exe -B -m pytest components/c3_aggression_detection/tests components/c3_aggression_detection/tests_optional dashboard/backend/test_c3_integration.py -q -p no:cacheprovider
```

## Research blocker and next justified experiment

The training-loss change improves the small internal proxy cohort but adds
no Re-DID sensitivity and increases mistimed warnings. The current evidence
does not establish reliable early aggression prediction. Publisher fight
onset proxies do not identify which preceding behavior is a threatening cue.
No training reweighting can turn them into verified cue annotations.

The next data-side step is a prospectively frozen expansion of source-diverse
UBI fitting/development caches and longer unseen no-fight controls, retaining
publisher labels as weak proxies. Fix the source roster, compute budget and
selection rule before running that experiment; keep the locked test excluded.
A fresh documented first-contact corpus is still needed to evaluate generalization
without repeatedly inspecting Re-DID. That step can avoid new manual labels,
but it cannot guarantee a gain in recall or low false alarms.
