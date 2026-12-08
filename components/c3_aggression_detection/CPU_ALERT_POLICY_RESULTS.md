# CPU alert-policy diagnosis

The policy experiment retained the existing 0.84 threshold and original
notification settings. Development selection found no improvement from faster
smoothing, two-observation confirmation or scene-based RGB identity handling
under the baseline false-alarm and off-window warning limits.

The frozen model weights were reused. Each of four policies was evaluated at
91 enabled thresholds and one disabled threshold on UBI internal development
only. The chosen policy was saved before replaying the previously observed
Re-DID corpus and the longer no-fight control corpus.

## Missed threshold crossings

Seven Re-DID clips crossed the raw threshold inside the 1–3 second target band
without issuing a timely notification.

| Sources | Observed mechanism |
|---|---|
| pos_006, pos_008, pos_015 | Brief raw peaks remained below the smoothed threshold |
| pos_010, pos_016 | Target-band identity resets disrupted confirmation history |
| pos_009 | Confirmed target-band scores followed an earlier notification |
| pos_018 | Confirmation and episode/cooldown behavior limited timely notification |

The per-decision audit preserves raw scores, smoothed scores, identity-reset
flags and suppression reasons. Multiple causes can affect a recording. These
observations are diagnostic evidence and were not used to tune external
thresholds.

| Selected-policy replay | Result |
|---|---:|
| Re-DID timely warnings | 3/26 |
| Re-DID recall | 11.54% |
| Off-window warnings in fight clips | 4 |
| Alarms on short no-fight controls, 192 seconds | 0 |
| Alarms on longer no-fight controls, 480 seconds | 0 |

The lack of a selected policy improvement means notification latency alone
does not resolve the current recall limitation. These are repeated diagnostic
datasets. A new untouched benchmark is still required to substantiate transfer.

- [Frozen policy and development results](outputs/cpu_policy_v1/frozen_policy.json)
- [Seven-source diagnostic audit](outputs/cpu_policy_v1/missed_crossings.json)
- [Per-decision external timeline](outputs/cpu_policy_v1/external_policy_timeline.csv)
- [Comparison](outputs/cpu_policy_v1/comparison.json)

The shared causal decision class now supports explicit confirmation-window
and hit-count settings. Its default remains three observations with two hits.
Regression tests cover default timing, faster confirmation, missing evidence
and scene changes. The complete suite passed **323 tests and 65 subtests**,
with one existing Starlette dependency warning.

```powershell
Set-Location 'C:\Users\Kulanjana\Downloads\J26-DS-320\components\c3_aggression_detection'
$runTag = Get-Date -Format yyyyMMdd_HHmmss
& ..\..\.venv\Scripts\python.exe -B -m src.cpu_policy_experiment --manifest outputs/first_contact_full_v1/colab_bundle/gpu_inputs/benchmark.json --features outputs/first_contact_full_v1/cpu128_embeddings --checkpoint outputs/cpu_early_fusion_v1/candidate.pt --control-manifest outputs/temporal_frozen_v1/long_controls_inputs/benchmark.json --control-features outputs/temporal_frozen_v1/long_controls_embeddings --out "outputs/cpu_policy_$runTag"
```
