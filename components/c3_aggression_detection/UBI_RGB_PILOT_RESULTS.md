# UBI-Fights RGB and pose pilot

In the matched replay, RGB + pose warned on **2 of 13 fights**, versus **1 of
13** for the current ST-GCN. Off-target notifications fell from 8 to 2. The
models warned on different fights, and the gain is limited to these short
validation contexts. The pilot is an experimental checkpoint.

The experiment measures issued research warnings one to three seconds before
the first publisher-annotated fight onset. It reuses the original UBI-Fights
labels and the established fitting and development source groups. The locked
test recordings play no role in feature extraction, fitting, thresholds or
comparison.

## Method

Torchvision MC3-18 supplies 512 RGB features per observation. Its published
Kinetics-400 weights are frozen. Each input uses eight target sample positions
over 0.875 seconds ending at the decision frame. Positions are rounded back to
original recording frames. Windows that cross the latest known scene boundary
are withheld. The feature cache records exact frame numbers with source, checkpoint
and feature digests. The CPU pilot uses eight frames and the official spatial
crop and normalization. [Torchvision MC3-18 documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.video.mc3_18.html)

The new heads use the prior experiment's source-balanced fitting loss and
same-recording ranking term. Each fitting source supplies up to five sampled
windows per class, with the same fitted windows for RGB and RGB + pose. The
fused readout combines RGB and cached pose descriptors plus a pose availability
flag. It can score windows with available RGB and missing pose.

The comparison uses the current ST-GCN, the previous learned pose readout, RGB,
and RGB + pose. All four run on the same 0.4-second minimum decision spacing and
scene-level confirmation policy. The current model uses its stored onset
threshold. The other thresholds are chosen on internal development sources to
maximize timely warnings within the current model's development limits on total
off-target and no-fight notifications. These controls make this an ablation of
modalities at a common cadence. The older dashboard test used a 0.2-second
spacing and per-track resets and has a different operating point.

The validation comparison keeps the earlier eight fight and eight no-fight
contexts and the additional five fight and eight no-fight contexts separate.
Evaluation includes each eligible event even when a modality abstains. Window
ranking is calculated on the same labeled decisions with evidence available
to all four methods. The number of scored decisions is reported independently.

## Measured results

| Model | Historic timely | Additional timely | Total timely | Off-target notifications | Notifications on no-fight clips | Scored decisions |
|---|---:|---:|---:|---:|---:|---:|
| Current ST-GCN | 0/8 | 1/5 | 1/13 | 8 | 4 | 363/580 |
| Previous learned pose head | 0/8 | 0/5 | 0/13 | 3 | 2 | 363/580 |
| RGB only | 0/8 | 0/5 | 0/13 | 0 | 0 | 493/580 |
| RGB + pose | 1/8 | 1/5 | 2/13 | 2 | 1 | 493/580 |

Off-target counts include no-fight notifications and warnings outside the
1–3 second window on fight clips. No-fight notifications are a subset of that
column. These short clips do not establish an operational false-alarm rate.

RGB + pose warned on `f_43_1_0_0_0` at 3.00 seconds and `f_3_1_0_0_0` at
2.07 seconds before their annotated starts. It missed the only timely event
flagged by the current ST-GCN, `f_138_0_0_0_0`, which had 2.87 seconds of lead
with the current model. RGB added scores at 149 decisions where the pose model
abstained and missed 19 decisions where pose was available. Net coverage went
from 62.6% to 85.0%. These coverage results do not identify which input caused
any individual warning.

| Model | Historic AP / AUROC | Additional AP / AUROC |
|---|---:|---:|
| Current ST-GCN | 0.288 / 0.548 | 0.201 / 0.588 |
| Previous learned pose head | 0.222 / 0.446 | 0.214 / 0.655 |
| RGB only | 0.257 / 0.386 | 0.184 / 0.590 |
| RGB + pose | 0.236 / 0.324 | 0.208 / 0.588 |

These are window rankings on 148 historic and 142 additional matched valid
decisions. The event-level point improvement did not translate to consistently
better window ranking. The small cohorts and reused validation data limit
generalization claims. Early lead is measured on the video timeline relative
to dataset annotations. Live delivery and time before physical contact remain
unverified.

Both RGB heads fitted on 242 positive and 328 negative windows from 74 sources,
with 43 sources used for within-recording ranking. Thirty-one other training
sources supplied internal development data. The current model emitted eight
off-target and one no-fight notifications there. Under those limits, thresholds
were 0.86 for the learned pose head and 0.79 for RGB + pose. RGB alone produced
no timely development hit within the limits and selected the disabled operating
point. Its raw scores remain available for the coverage and ranking analyses.

The C3 and backend test suite passed 303 tests and 65 subtests. Fitting,
development and the two validation lists had distinct source groups. Results
and per-decision scores are in `outputs/rgb_onset_pilot_v1/{historical,additional}`.
The learned readouts and selection report are in `outputs/rgb_onset_pilot_v1/fit`.

## PowerShell commands

The pilot uses the project's Python environment with compatible PyTorch and
Torchvision installations. This run used PyTorch 2.14.1+cpu and Torchvision
0.29.1+cpu. The encoder weights are stored under the run's `encoder/checkpoints`
directory. The `--device cuda` option is available for a compatible environment
with the same source recordings and pose caches.

```powershell
Set-Location 'C:\Users\Kulanjana\Downloads\J26-DS-320\components\c3_aggression_detection'
$pilotPython = '..\..\.venv\Scripts\python.exe'
$encoder = 'outputs/rgb_onset_pilot_v1/encoder/checkpoints/mc3_18-a90a0ba3.pth'
$pilotRun = 'outputs/rgb_onset_pilot_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
& $pilotPython -B -m src.rgb_onset_pilot fit --run $pilotRun --encoder-weights $encoder
& $pilotPython -B -m src.rgb_onset_pilot compare --run $pilotRun --encoder-weights $encoder --label historical
& $pilotPython -B -m src.rgb_onset_pilot compare --run $pilotRun --encoder-weights $encoder --label additional --val-index outputs/early_onset_ubi_v1/fresh_validation/val_index.json
```
