# CPU early-warning experiment · 9 December 2026

A CPU-compatible probe increased timed Re-DID warnings from 1/26 for the previous
temporal comparator to **3/26 (11.54% recall)**. Current ST-GCN produced 0/26.
It produced zero alarms across the 192-second original UBI controls and the
480-second longer UBI controls. Off-window warnings in fight recordings rose
to four. This remains a research candidate with limited sensitivity.

## Change and selection

The previous temporal probe abstained whenever an earlier RGB feature was
unavailable. The new representation retains the current RGB embedding, puts
zero in unavailable change features and supplies a separate availability mask.
Once a compatible earlier observation arrives, its difference from the current
embedding becomes available. Past observations must be in the same scene and
0.8–1.6 seconds earlier. An ablation additionally supplies the current pose
score, pose visibility mask, pose-score change and its availability mask.

Both probes fitted 242 weak positive and 328 weak negative UBI windows using
the original source groups. Internal development selected the history-mask
probe at threshold 0.84. It detected 1/18 development onsets, raised zero
no-fight alarms and three off-window warnings. The pose-fusion ablation was
disabled by its selected threshold. The selected checkpoint was saved before
external diagnostic replay. Development sensitivity fell below the prior
temporal probe's 2/18. This prevents claiming a reproducible overall gain.

The implementation reuses existing V-JEPA CPU embeddings, the existing linear
readout trainer, group weighting and causal notification policy. Runtime
requires no new encoder training. Recorded observations are bounded by each
decision timestamp. There are no new manual annotations or generated contact
labels. Default dashboard deployment remains on the preserved checkpoint.

| Diagnostic endpoint | ST-GCN | Previous temporal V-JEPA | History-mask V-JEPA |
|---|---:|---:|---:|
| Re-DID warnings 1–3 s before contact | 0/26 | 1/26 | 3/26 |
| Re-DID recall | 0% | 3.85% | 11.54% |
| Off-window warnings in fight recordings | 2 | 1 | 4 |
| Alarms on 24 short UBI controls, 192 s | 7 | 0 | 0 |
| Alarms on 12 longer UBI controls, 480 s | 8 | 0 | 0 |

The three warnings precede published contact in `pos_017_small` by 2.48 s,
`pos_020_small` by 1.62 s and `pos_029_small` by 1.28 s. These also satisfy
the one-frame timing sensitivity check. Re-DID has been examined in earlier
experiments. All figures are repeated diagnostics, and the thresholds used
UBI internal development only. Zero alerts on 672 seconds give an approximate
one-sided 95% Poisson upper limit of 16.05 false alarms per hour. Longer
exposure and fresh sources are needed to establish a low operational rate.

## Additional first-contact dataset search

Xentim's Violence Detection v1.1 is a newly identified option with frame labels
and first-contact timestamps, 24 simulated events in the free sample, 288
camera sequences and 12 views of each event. It contains skeleton data. It
requires authenticated acceptance of access conditions, and its sample is
licensed for internal evaluation. Publication and training permissions must be
established before a paper uses it. Access is currently blocked by that gate.
The data cannot supply an RGB V-JEPA comparison. Views of one simulated event
must stay in the same split. [Publisher](https://xentim.com/datasets/violence-detection/)
· [Dataset card and access conditions](https://huggingface.co/datasets/xentim/violence-detection-sample)

BEHAVE's older Edinburgh interaction corpus is freely available with acted
fighting and frame intervals. Its documentation defines activity start/end,
and does not establish first physical contact as the interval boundary. It can
support an activity-detection transfer test. Its boundaries do not establish
a strict first-contact anticipation endpoint. [Official interaction release](https://groups.inf.ed.ac.uk/vision/DATASETS/BEHAVEDATA/INTERACTIONS/index.html)

The additional real street-fight study's footage is restricted by privacy and
ethics. A second freely downloadable real-video corpus with sufficiently
documented first-contact labels and prehistory was not verified in this search.
[Study and data availability statement](https://pmc.ncbi.nlm.nih.gov/articles/PMC11664032/)

## Saved artifacts and reproduction

- [Candidate readout](outputs/cpu_early_fusion_v1/candidate.pt)
- [Development selection](outputs/cpu_early_fusion_v1/development.json)
- [Current-model and candidate comparisons](outputs/cpu_early_fusion_v1/comparison.json)
- [Feature masks and source selection implementation](src/cpu_early_fusion.py)

The full Component 03, optional and shared-backend suite passed 321 tests and
65 subtests. One existing Starlette dependency deprecation warning remains.
The new regression test checks missing evidence, scene changes and masked
pose differences. `git diff --check` passed.

```powershell
Set-Location 'C:\Users\Kulanjana\Downloads\J26-DS-320\components\c3_aggression_detection'
$runTag = Get-Date -Format yyyyMMdd_HHmmss
& ..\..\.venv\Scripts\python.exe -B -m src.cpu_early_fusion --manifest outputs/first_contact_full_v1/colab_bundle/gpu_inputs/benchmark.json --features outputs/first_contact_full_v1/cpu128_embeddings --control-manifest outputs/temporal_frozen_v1/long_controls_inputs/benchmark.json --control-features outputs/temporal_frozen_v1/long_controls_embeddings --out "outputs/cpu_early_fusion_$runTag"
```
