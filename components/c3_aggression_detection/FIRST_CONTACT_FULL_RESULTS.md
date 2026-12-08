# Component 03 · Full Re-DID first-contact comparison

All **30 official reduced-resolution Re-DID fight recordings** were downloaded
from the university archive into `outputs/first_contact_full_v1/redid`. Each
extracted AVI passed the publisher ZIP member CRC check and has a recorded
SHA-256 in the [download receipt](outputs/first_contact_full_v1/redid/download.json).
The run uses the original [published contact frames and timestamps](outputs/first_contact_annotations_v2/redid_publisher_sources.csv).
[Re-DID dataset and annotation protocol](https://loki.disi.unitn.it/~ReDID/)

The joint replay includes **26 eligible first contacts**. Four recordings
(`pos_004`, `pos_011`, `pos_012`, `pos_014`) lack the four seconds of pre-contact
footage required by the previously established protocol. The 24 fixed UBI
no-fight validation controls provide 192 seconds of shared negative exposure.
Both methods use the same decision timestamps, three-decision confirmation,
identity/scene reset rules and cooldown. None of the locked UBI test recordings
was used. Lead times use source-video timestamps.

| Metric | Current ST-GCN | V-JEPA 2.1 local CPU (128 px) | V-JEPA 2.1 Colab GPU (384 px) |
|---|---:|---:|---:|
| Timely warnings on Re-DID | 0/26 | 0/26 | GPU run pending |
| 1–3 s warning recall | 0% | 0% | GPU run pending |
| Warnings outside the target band in fight clips | 2 | 0 | GPU run pending |
| False alarms on 24 UBI controls | 7 | 0 | GPU run pending |
| False alarms per normalized control hour | 131.25 | 0 | GPU run pending |
| Re-DID scoring coverage | 241/503 | 425/503 | GPU run pending |

The per-hour rate is normalized from 3 minutes and 12 seconds of selected
no-fight video. Longer continuous recordings are needed to estimate a field
false-alarm rate. The zero V-JEPA alert count reflects a disabled alert policy
(threshold `1.000001`). Of the 91 enabled thresholds examined on internal UBI
development data, ten met both alert limits. They caught **0 of 18** development
onsets within 1–3 seconds. The best unconstrained development threshold caught
**11 of 18**, with 11 false alarms on the development no-fight controls and 41
off-window warnings. The development limits were two and four, respectively.
The frozen policy was applied as selected, with Re-DID reserved for evaluation.
[Baseline report](outputs/first_contact_full_v1/colab_bundle/current_summary.json)
· [Paired result](outputs/first_contact_full_v1/cpu128_comparison/comparison.json)
· [Development threshold diagnostics](outputs/first_contact_full_v1/cpu128_comparison/diagnostics.json)

On 14 Re-DID clips with paired valid scores both inside the 1–3 s band and
earlier in the same recording, source-averaged ranking AUROC was **0.669** for
ST-GCN and **0.613** for V-JEPA. This diagnostic uses the same scored decisions
for both models and measures whether nearer pre-contact windows score higher.
It is separate from event warning recall.

## Execution and reproducibility

The available Windows computer runs CPU-only PyTorch. An authenticated Colab
GPU runtime was unavailable. The full [Colab notebook](COLAB_FIRST_CONTACT.ipynb)
and [input bundle](outputs/first_contact_full_v1/colab_bundle/COLAB_FIRST_CONTACT_INPUTS.zip)
were verified locally. The bundle contains 115 UBI fit sources, 31 separate
internal development sources, 26 Re-DID evaluation clips and 24 UBI controls.
Its ZIP contents and source-image hashes were checked. The GPU notebook uses
Meta's official 384-pixel checkpoint and an available Colab GPU.

The local comparison uses the same frozen V-JEPA 2.1 ViT-B/16 architecture with
a 128-pixel crop and a SHA-256-pinned encoder-only conversion of Meta's weights
rounded to float16 in the archive and loaded into the CPU model. It uses the
same eight causal RGB observations and a fitted linear readout. The run
computed 2,297 embeddings in approximately 17.5 minutes before fitting on 242
positive and 328 negative weak UBI windows. Re-DID frames
contribute no fitting or threshold-selection examples. [Official encoder code](https://github.com/facebookresearch/vjepa2/tree/204698b45b3712590f06245fbfba32d3be539812)
· [Encoder-only conversion and checksum](https://huggingface.co/mnmly/vjepa2.1-vit-base-384/blob/2731f6520894d438b9016828831a6de6f9f9c16f/README.md)

Rebuild the full comparison bundle from the existing downloaded videos with:

```powershell
Set-Location 'C:\Users\Kulanjana\Downloads\J26-DS-320\components\c3_aggression_detection'
$tag = Get-Date -Format yyyyMMdd_HHmmss
& ..\..\.venv\Scripts\python.exe -B -m src.contact_gpu_inputs --annotations outputs/first_contact_v1/redid_small_actions.zip --contact-table outputs/first_contact_annotations_v2/redid_publisher_sources.csv --videos outputs/first_contact_full_v1/redid --out "outputs/first_contact_full_v1/replay_$tag"
```

Component 03, optional and shared-backend integration suites passed **318 tests
and 65 subtests**. The default model, locked UBI split, existing annotations and
dashboard were preserved.
