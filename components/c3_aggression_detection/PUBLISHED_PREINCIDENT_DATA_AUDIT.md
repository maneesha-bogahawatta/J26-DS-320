# Published pre-incident dataset access audit — 9 December 2026

**New training is blocked by data availability.** A matching published study
was located, but an obtainable release of its pre-incident annotation files,
source mapping and usable terms was not verified. No new dataset was silently
substituted, no manual/AI truth labels were fabricated and no new model was
trained. The requested new-model comparison therefore remains incomplete.

This is not a claim that no suitable dataset exists. It is the result of checking
the specific primary sources and access routes listed below. A paper, public
source videos, AI-produced onset corrections and a downloadable pre-incident
annotation release are different evidence.

## Closest matching study

Penchala et al., *Can We Anticipate Violence? Multimodal Learning from
Pre-Incident Behavioral Cues*, arXiv:2609.40014, September 2026, reports a
443-example curated XD-Violence task. Section 4.1 describes manual pre-incident
review and No/Low/Medium/High Risk categories, with incident footage excluded
and source-separated partitions. This is a good semantic match for pre-incident
risk training. The inspected article does not provide a verified downloadable
manifest with those labels and source offsets. Its classification results do
not establish continuous first-contact 1–3-second recall or alarms/hour.
[Primary article](https://arxiv.org/html/2609.40014v1)

Required existing artifacts: source IDs, pre-incident intervals/source offsets,
risk labels, group/split assignments, research training/publication terms and
the definition of any available incident/contact timestamp. Access to the
original XD-Violence videos alone does not reconstruct this curated label set.

A local [request draft](PREINCIDENT_DATA_REQUEST_DRAFT.md) asks for those existing
files, not new annotation work. **It has not been sent.** No private dataset
access or publisher acceptance was assumed.

## Other candidates checked

| Candidate | What was verified | Why it is not used for the requested new training |
|---|---|---|
| [Blunsden & Fisher pre-fight study, 2009](https://homepages.inf.ed.ac.uk/rbf/PAPERS/sbvisapp09.pdf) | Paper describes separately created Pre-Fight/Fight/Post-Fight/Normal labels for BEHAVE and CAVIAR | Downloadable release of these extra labels was not verified; ordinary BEHAVE activity markup is not the paper's pre-fight annotation file |
| [Xentim v1.1 sample](https://huggingface.co/datasets/xentim/violence-detection-sample) | Synthetic skeleton phases/actions and first-contact fields are advertised | Files require login/conditions acceptance; accessible card says internal evaluation only; exact phase schema and training/publication permissions remain unverified; no RGB |
| [VA30 / violence_anticipation](https://github.com/nathangamache/violence_anticipation) | Published derived anticipation targets and onset corrections exist | README explicitly identifies the corrections as AI visual review with language-model reconciliation, not human annotation; not a verified cue-label upgrade; media/features not redistributed |
| [HIVAU-70k / Holmes-VAU](https://github.com/pipixin321/HolmesVAU) | Hierarchical anomaly data with manual segmentation and model-generated language | Event boundaries/instruction captions do not establish verified pre-incident cues or first physical contact |
| [Violence-Cap](https://huggingface.co/datasets/bart-khalid/Violence-Cap) | Frame violence labels/captions and video-grouped splits | Explicit pre-incident cue and first-contact labels were not established; captions were not promoted into verified precursor labels |

Xentim remains a possible synthetic skeleton transfer source after legitimate
access and terms clarification. It would require keeping synthetic ground
truth separate from real CCTV results and grouping all camera views of an
event together. Its accessible card does not authorize treating it as an
immediately available RGB pre-incident training set.

The Elicit connector was also attempted for academic discovery but was not
signed in. Primary web sources were used instead. Search-engine/paper-index
snippets were not accepted as proof that annotation files can be downloaded.

## Current best reference — actually reproduced on CPU

Replayed all saved temporal-ranking heads using existing authenticated caches,
without fitting or threshold selection. The best previously observed
experimental trial remains `temporal_pairs_03`:

| Metric | Frozen current-best experimental reference | New published-label model |
|---|---:|---|
| Re-DID 1–3 s timely warnings | 5/26 | Not trained |
| Timely recall | 19.23% | Not available |
| Conservative one-frame timing hits | 5/26 | Not available |
| Median lead | 2.48 s | Not available |
| Off-window warnings on fight recordings | 4 | Not available |
| Alarms on 42 weak no-fight controls, 1,032 s | 1 | Not available |
| Observed pooled control alarms/hour | 3.49 | Not available |

These are **reproduced old diagnostic results**, not a new improvement or an
untouched external test. Control labels remain weak publisher no-fight labels;
the alarm has not been independently adjudicated. The 17 min 12 s exposure is
too small to establish operational reliability. “Current best” means best
observed experimental diagnostic recall, not development-selected deployment.
The default dashboard checkpoint was not changed.

## Completed supporting work

- Recorded candidate-level evidence and unresolved access/label questions in
  `outputs/published_preincident_audit_v1/datasets.json`.
- Added `--diagnose-only` and optional separate `--diagnostics-out` to the
  existing `src/cpu_pairwise_experiment.py`. Baseline reports can now be
  regenerated without training any head. No duplicate training pipeline added.
- The saved-model replay exactly matches the previous diagnostic report.
- **Nine relevant regression tests passed**, including a new guard proving that
  diagnostics-only execution cannot call the fitting path.
- All four older frozen-policy hashes remain unchanged; the best trial's
  current hash and reference metrics are in `comparison.json`.
- No locked UBI test source was fitted, tuned or evaluated. Models, annotations,
  datasets, caches, dashboard and teammate components are preserved.
- No email was sent, licence condition accepted, purchase made, commit created
  or push performed.

## Exact PowerShell commands

Reproduce the existing reference without training; use a fresh report directory:

```powershell
Set-Location 'C:\Users\Kulanjana\Downloads\J26-DS-320\components\c3_aggression_detection'
$runTag = Get-Date -Format yyyyMMdd_HHmmss
& ..\..\.venv\Scripts\python.exe -B -m src.cpu_pairwise_experiment --manifest outputs/first_contact_full_v1/colab_bundle/gpu_inputs/benchmark.json --features outputs/first_contact_full_v1/cpu128_embeddings --control-manifest outputs/temporal_frozen_v1/long_controls_inputs/benchmark.json --control-features outputs/temporal_frozen_v1/long_controls_embeddings --extra-control-manifest outputs/fresh_frozen_controls_v1/inputs/benchmark.json --extra-control-features outputs/fresh_frozen_controls_v1/embeddings --out outputs/cpu_temporal_pairwise_final_v1 --diagnose-only --diagnostics-out "outputs/published_preincident_audit_v1/replay_$runTag"
```

Relevant tests from the component directory:

```powershell
$env:PYTHONPATH = @((Join-Path (Get-Location) 'data/phase1_work/testdeps'), (Get-Location).Path) -join ';'
& ..\..\.venv\Scripts\python.exe -B -m pytest tests/test_temporal_pairwise.py tests/test_frozen_cpu_comparison.py tests/test_causal_latent_gru.py -q -p no:cacheprovider
```

New-model CPU training and a fair comparison can proceed once an actual
annotation release and its media mapping/terms are available. No command is
presented as if it could train on label files that have not been obtained.
