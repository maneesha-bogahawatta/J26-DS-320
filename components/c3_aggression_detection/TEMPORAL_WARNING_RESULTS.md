# Temporal warning results

The frozen V-JEPA temporal model warned on **1 of 26 Re-DID first contacts**
inside the 1–3 second band. Current ST-GCN warned on zero. The timely warning
was at 16.32 seconds in `pos_029_small`, whose published first contact is at
17.6 seconds. Recall is **3.85%**. This remains insufficient for a reliable
early-warning system.

The first temporal policy compares current embeddings with observations from
0.8–1.6 seconds earlier in the same scene. Its threshold of 0.95 was selected
on the existing UBI internal development split. The checkpoint was saved before
its external replay. The experiment uses CPU inference with a 128-pixel crop.
Colab GPU access remains unavailable.

| Evaluation | Current ST-GCN | Temporal V-JEPA | Temporal V-JEPA with ranking loss |
|---|---:|---:|---:|
| UBI internal development timely warnings | 2/18 | 2/18 | 2/18 |
| Re-DID timely warnings | 0/26 | 1/26 | 1/26 |
| Off-band warnings in Re-DID clips | 2 | 1 | 2 |
| Alarms on 24 original short no-fight controls, 192 seconds | 7 | 0 | 0 |
| Alarms on 12 fresh no-fight windows, 480 seconds | 8 | 0 | 0 |

The 12 fresh controls were selected by stable source hash order from unused
UBI validation groups. Each contributes one 40-second center window. They
exclude the existing benchmark sources and earlier heuristic control scans.
The 480 seconds give 60 alarms/hour for ST-GCN and zero observed alarms for
the temporal model. With zero events in eight minutes, the approximate
one-sided 95% Poisson upper rate is still **22.5 alarms/hour**. Longer footage
and independent CCTV sources are needed to estimate operational performance.

The added ranking experiment used the existing loss implementation to encourage
near-onset fitting windows to score above earlier fitting windows in the same
recording. Its coefficient was fixed at 0.1. Fitting and threshold selection
used only UBI train/development groups. Re-DID had been examined in previous
experiments, so these results are repeated diagnostic comparisons. They do
not establish an untouched independent test. The ranking variant increased
off-band alerts without increasing timely recall. Keep the first temporal
checkpoint as a research comparator.

The research objective remains incomplete. An improved learned representation
alone has not produced adequate early recall. Further decisions should use
new first-contact sources and new no-fight footage. The available real-world
contact corpus is Re-DID, and the additional public OSF material inspected in
this work provides coded video-data tables. Matching usable video access and
contact definitions have not been established. The street-fight research study
with independent human coding explicitly restricts public data access.
[Re-DID source](https://loki.disi.unitn.it/~ReDID/)
· [Additional coded-data repository](https://osf.io/f25nq/)
· [Restricted human-coded street-fight study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11664032/)

## Artifacts

- [First frozen temporal checkpoint](outputs/temporal_frozen_v1/temporal_readout.pt)
- [First policy Re-DID replay](outputs/temporal_frozen_v1/redid_replay/comparison.json)
- [Fresh no-fight roster](outputs/temporal_frozen_v1/long_controls_inputs/control_roster.json)
- [Fresh no-fight results](outputs/temporal_frozen_v1/long_controls_replay/comparison.json)
- [Ranking-loss development comparison](outputs/temporal_ranking_v1/development_ablation.json)
- [Ranking-loss Re-DID replay](outputs/temporal_ranking_v1/redid_replay/comparison.json)
- [Ranking-loss no-fight replay](outputs/temporal_ranking_v1/long_controls_replay/comparison.json)

To reproduce the fixed first temporal policy:

```powershell
Set-Location 'C:\Users\Kulanjana\Downloads\J26-DS-320\components\c3_aggression_detection'
$runTag = Get-Date -Format yyyyMMdd_HHmmss
$full = 'outputs/first_contact_full_v1'
& ..\..\.venv\Scripts\python.exe -B -m src.vjepa_temporal_replay --manifest "$full/colab_bundle/gpu_inputs/benchmark.json" --features "$full/cpu128_embeddings" --policy outputs/temporal_frozen_v1/temporal_readout.pt --out "outputs/temporal_replay_$runTag"
```

All model variants and prior evidence remain versioned. The default checkpoint,
datasets and locked test partition are preserved. Nothing was committed or pushed.
