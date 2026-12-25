# CPU temporal pairwise-ranking experiment — 9 December 2026

**An exploratory pairwise-ranking head achieved 5/26 timely Re-DID warnings
(19.23%), versus 3/26 for the preceding UBI loss candidate and 4/26 for the
BEHAVE candidate.** On the same 1,032 seconds of weak no-fight controls it
emitted one alarm, compared with one for the preceding UBI candidate and four
for BEHAVE. These are repeated diagnostics, not independent validation.

Importantly, development selection retained the original mean-ranking control.
The new 5/26 head is a saved **experimental trial**, not the selected model or
the deployed default. No reliable early-aggression claim or goal completion is
made from five detected events on previously examined recordings.

## Change and rationale

The earlier ranking loss compared a source's mean positive feature with its
mean negative feature. Averaging can hide a high-scoring individual negative.
The new optional loss compares every eligible near-onset example with every
earlier negative from the same video context and scene. Each context has equal
total ranking weight regardless of its number of pair comparisons.

The objective is the existing source/class-balanced binary cross-entropy plus
L2 regularization and:

`rank_weight * mean_context(mean_pairs(softplus(0.5 - (near_logit - earlier_logit))))`

The margin 0.5 is in logit units, not seconds or confidence percentage. Fitting
still uses existing training-only hard-negative reweighting with strength 3
and L2 penalty 0.3. The frozen encoder and linear-head architecture do not
change. The new head learns from current/past RGB features; training labels
reference a future publisher onset, as required for an anticipation target.

## Data and safety boundaries

- Reused the authenticated V-JEPA 2.1 CPU128 embedding cache and existing
  recent/change/history-mask feature builder; no video encoding was repeated.
- Fitted on **115 UBI training source groups**, 242 weak positive and 328 weak
  negative windows. Positives are publisher weak-onset 1–3-second proxies,
  not verified threatening cues or newly verified contact labels.
- The ranking audit found **43 eligible context/scene groups and 1,036 pair
  comparisons**. A negative must be strictly earlier than the first near-onset
  example in its context/scene. Later negatives and other scenes/contexts cannot
  become temporal predecessors. This adds no future frame to online features.
- Development remains source-separated within the existing UBI training
  partition: 18 eligible onset contexts and seven short no-fight contexts.
- No BEHAVE or RWF labels are added to this fitting experiment. Their preceding
  transfer results supply historical comparators, not new supervision.
- Locked UBI test sources are absent from fitting, selection and evaluation.
  Original models, annotations, datasets and caches are retained.

## Configurations and development selection

Three configurations were defined before fitting. Thresholds use the existing
development-only search and ST-GCN alarm/off-window budgets. Selection maximizes
development timed hits, then fewer no-fight alarms, then fewer off-window
warnings. Exact ties retain the first control configuration.

| Configuration | Ranking weight | Threshold | Dev timely hits / 18 | Dev no-fight alarms | Dev off-window warnings |
|---|---:|---:|---:|---:|---:|
| Mean-ranking control — selected | 0.1 | 0.76 | 3 | 0 | 3 |
| Context/scene pairwise ranking | 0.1 | 0.76 | 3 | 0 | 3 |
| Stronger context/scene pairwise ranking | 0.3 | 0.77 | 3 | 0 | 4 |

**There is no development improvement.** The stronger pairwise head adds one
off-window development warning. External diagnostics are reported for all
frozen trials, not used to replace this selection result. No external score,
clip identity or first-contact timestamp enters fitting or threshold selection.

## Repeated diagnostic comparisons

| Endpoint | Current ST-GCN | Previous UBI loss head | Previous BEHAVE head | Pairwise weight 0.3 — exploratory |
|---|---:|---:|---:|---:|
| Timely warnings 1–3 s before Re-DID contact | 0/26 | 3/26 | 4/26 | **5/26** |
| Timed warning recall | 0% | 11.54% | 15.38% | **19.23%** |
| Off-window warnings on fight recordings | 2 | 5 | 4 | 4 |
| Alarms on 24 short controls / 192 s | 7 | 0 | 0 | 0 |
| Alarms on 12 longer controls / 480 s | 8 | 0 | 3 | 0 |
| Alarms on six later controls / 360 s | 10 | 1 | 1 | 1 |
| Total alarms / 1,032 s | 25 | 1 | 4 | **1** |
| Observed control alarms/hour, pooled | 87.21 | 3.49 | 13.95 | **3.49** |

Thus recall rises by two events versus the UBI loss control while its no-fight
alarm count stays unchanged. Versus BEHAVE it detects one more event and emits
three fewer control alarms. This is a measured diagnostic trade-off, not a
statistically established or independently replicated generalization gain.

The weaker pairwise head detects 4/26 events, emits five off-window warnings
and the same single no-fight alarm. Stronger pairwise warnings precede
published Re-DID contact by:

| Source | Lead time |
|---|---:|
| `pos_010_small` | 2.50 s |
| `pos_017_small` | 2.48 s |
| `pos_020_small` | 1.62 s |
| `pos_025_small` | 2.48 s |
| `pos_029_small` | 1.28 s |

Median lead is **2.48 s**. All five pass the existing one-frame timing
sensitivity check. Versus the mean-ranking control, `pos_010_small` and
`pos_017_small` are additional hits. No rule names or specially adjusts either
clip. All three fitted heads retain the known control warning on
`n_337_0_0_1_0` at 15.2 s.

No-fight labels remain weak publisher labels; these alarms are not independent
human-adjudicated false positives. The pooled exposure is just 17 min 12 s.
It combines previously examined cohorts. First-contact diagnostic timestamps
come from the existing publisher Re-DID protocol; verified threatening-cue
supervision remains absent. These results do not establish reliable verified
1–3-second aggression prediction or an acceptable operational false-alarm rate.

## Verification and implementation

- **333 tests and 65 subtests passed**, one existing Starlette/httpx warning.
- New regression coverage rejects cross-context/scene ranking and negatives
  occurring after near-onset examples; nonfinite timelines are rejected.
- All three head tensors, development selections and diagnostic results are
  **bit-identical across repeated CPU fits**. This establishes computational
  reproducibility, not replication on independent data.
- The mean-ranking control is bit-identical to the preceding saved UBI loss
  checkpoint, validating that default trainer behavior was preserved.
- `src/early_onset_experiment.py` and `src/vjepa_contact_probe.py` gain optional
  pairwise ranking; existing defaults retain their behavior.
- `src/cpu_pairwise_experiment.py` defines the bounded ablation, saves the plan
  before fitting and reuses existing training/replay modules.
- `src/cpu_early_fusion.py` optionally saves every trial before diagnostic replay.
- Default ST-GCN SHA256 remains
  `954559460c10b85c25b532b5f7aa7d28edb141f38b308ebaeb199aca6c4d7820`.
  No dashboard or teammate component changed; no commit or push was made.

## Saved artifacts

Under `outputs/cpu_temporal_pairwise_final_v1/`:

- `development.json`: selection retains `mean_ranking_control`.
- `candidate.pt`: selected control, **not** the 5/26 exploratory trial.
- `trials/temporal_pairs_03.pt`: experimental 5/26 head; not deployed.
- `trials/temporal_pairs_01.pt` and `trials/mean_ranking_control.pt`.
- `trial_diagnostics.json`: full per-source results for all frozen trials.
- Per-cohort/per-trial score and alert CSVs, `ranking_audit.json` and
  `verification.json`.

The experiment plan is `outputs/cpu_temporal_pairwise_final_v1.plan.json`.
The repeated execution remains in `outputs/cpu_temporal_pairwise_repeat_v1/`.
The initial execution is retained in `outputs/cpu_temporal_pairwise_v1/`.

## Exact PowerShell commands

Re-run with a fresh output directory. Existing checkpoints are not overwritten:

```powershell
Set-Location 'C:\Users\Kulanjana\Downloads\J26-DS-320\components\c3_aggression_detection'
$runTag = Get-Date -Format yyyyMMdd_HHmmss
& ..\..\.venv\Scripts\python.exe -B -m src.cpu_pairwise_experiment --manifest outputs/first_contact_full_v1/colab_bundle/gpu_inputs/benchmark.json --features outputs/first_contact_full_v1/cpu128_embeddings --control-manifest outputs/temporal_frozen_v1/long_controls_inputs/benchmark.json --control-features outputs/temporal_frozen_v1/long_controls_embeddings --extra-control-manifest outputs/fresh_frozen_controls_v1/inputs/benchmark.json --extra-control-features outputs/fresh_frozen_controls_v1/embeddings --out "outputs/cpu_temporal_pairwise_$runTag"
```

Tests from the repository root:

```powershell
Set-Location 'C:\Users\Kulanjana\Downloads\J26-DS-320'
$c3Project = Join-Path (Get-Location) 'components/c3_aggression_detection'
$env:PYTHONPATH = @((Join-Path $c3Project 'data/phase1_work/testdeps'), (Join-Path $c3Project 'data/dashboard_deps_v1'), $c3Project, (Join-Path $c3Project 'legacy'), (Join-Path (Get-Location) 'dashboard/backend')) -join ';'
& .\.venv\Scripts\python.exe -B -m pytest components/c3_aggression_detection/tests components/c3_aggression_detection/tests_optional dashboard/backend/test_c3_integration.py -q -p no:cacheprovider
```

## Research implication

The pairwise result is a useful hypothesis for a prospectively specified next
study. It cannot be promoted by selecting the largest Re-DID score after
inspecting these diagnostics. Further validation needs source-grouped model
selection and fresh contact-time positive events plus substantially longer
unseen benign exposure. The previous readiness audit found no unused UBI
validation positives meeting the existing prehistory protocol. No new manual
annotations were required for this experiment, but weak labels have not become
verified precursor ground truth. The overall research goal remains unmet.
