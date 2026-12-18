# Component 03 · Published first-contact benchmark

**Measured locally on 8 December 2026.** The current ST-GCN issued zero timely
warnings in eight Re-DID fight recordings. Its research policy issued seven
warnings on 24 short UBI-Fights no-fight validation controls. The Colab GPU
experiment has a prepared notebook and a locally verified input package. A
Colab runtime was unavailable to this chat, so V-JEPA performance is pending.

## Source data and endpoint

The [Re-DID authors](https://loki.disi.unitn.it/~ReDID/) explicitly anchor fight
intervals to the first contact between the subjects. The official reduced
annotation archive contains 30 fight files and 29 dancing annotation files. The
linked reduced video archive contains the 30 fight videos. Eight smaller fight
videos with first starts at or after frame 110 were selected by compressed size
before model scoring. All eight met the subsequent media-based ≥4 seconds of
available prehistory check. Each first fight start was converted to seconds
using the source FPS. The replay also checks a one-frame tolerance around the
1–3 s band. The original dataset defines first contact for its fight intervals,
and the available documentation does not establish independent agreement for
every frame or annotate which pre-contact behaviors represent aggression.
[Original Re-DID paper](https://loki.disi.unitn.it/~ReDID/ICIP_CameraReady.pdf)

Exact and aligned perceptual fingerprints screened these clips against known
UBI sources and each other. None were flagged. The screen can miss edited clips
and scenes reused inside longer recordings. Re-DID includes original mixed
camera viewpoints such as hand-held and dash-camera recordings.

## Current-model comparison reference

| Metric | Current ST-GCN | V-JEPA 2.1 |
|---|---:|---:|
| Timely 1–3 s warnings versus first contact | 0/8 | GPU run pending |
| 1–3 s event recall | 0% | GPU run pending |
| Re-DID pose score coverage | 79/151 decisions | GPU run pending |
| No-fight control alarms | 7 | GPU run pending |
| No-fight exposure | 192 seconds across 24 UBI sources | Same control timeline |
| False alarms per hour, normalized from control exposure | 131.25 | GPU run pending |

The guarded checkpoint's early threshold is 0.6038394570. Both methods replay
one decision every 0.4 seconds with the same causal smoothing, three-decision
confirmation, scene and identity resets, and cooldown. Clips without any
timely warning stay in the recall denominator. The control-hour number scales
up 192 observed seconds. It cannot establish an operational rate for continuous
CCTV. All leads use source-video timestamps and exclude network or live
processing latency. [Current summary](outputs/first_contact_v1/baseline/current_summary.json)
· [Scored timeline](outputs/first_contact_v1/baseline/current_scores.csv)

## Run V-JEPA 2.1 in Colab

Open [COLAB_FIRST_CONTACT.ipynb](COLAB_FIRST_CONTACT.ipynb) in an authenticated
Colab account, select an available GPU and run the cells. Upload the existing
[Colab input package](outputs/first_contact_v1/colab_bundle/COLAB_FIRST_CONTACT_INPUTS.zip)
when prompted. It contains sampled JPEG frames and therefore retains the
source datasets' research conditions. Keep the notebook and package private.
The package passed ZIP and per-source SHA-256 checks. It contains 115 UBI fit
sources, 31 internal development sources and the 32 external comparison contexts.
The notebook downloads the official 1.66 GB Meta checkpoint directly. It uses
the pinned release code, eight RGB frames whose last frame is at the decision
time, the official 384-pixel preprocessing and a frozen ViT-B/16 encoder.
The published endpoint returned HTTP 200. The checkpoint's ZIP metadata
contains the `ema_encoder` state expected by the pinned loader.
[Official Meta release](https://github.com/facebookresearch/vjepa2)

The RGB readout fits on the existing weak UBI train sources. Its threshold is
selected on a group-separated UBI development subset with the current model's
false-alarm and off-window counts as limits. The saved policy is then applied
to the Re-DID contact clips and UBI validation controls. No new annotations
are required, no locked UBI test clips are used, and the shared dashboard
and default checkpoint are preserved. The final cell exports the actual
`comparison.json`, thresholds, per-decision V-JEPA scores and fitted readout.

To reproduce the local current-model result from the project root:

```powershell
Set-Location components\c3_aggression_detection
$root = 'outputs/first_contact_v1'
$tag = Get-Date -Format yyyyMMdd_HHmmss
& ..\..\.venv\Scripts\python.exe -B -m src.compare_first_contact --annotations "$root/redid_small_actions.zip" --videos "$root/redid" --out "$root/baseline_$tag"
```

The benchmark tests exercise the recall denominator, abstention, negative
exposure calculation and complete fit/development/external replay with synthetic
fixtures. The Component 03, optional and shared-backend integration suites
passed **314 tests and 65 subtests**. The notebook's Python cells compiled
locally. These tests do not measure GPU model performance.
