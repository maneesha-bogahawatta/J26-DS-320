# First-contact warnings from frame zero

On 9 December 2026 the frozen development-selected RGB head and the exploratory pairwise RGB head each warned 2.60 seconds before publisher contact in Re-DID pos_010_small and 1.62 seconds before contact in pos_020_small. Each also emitted four other warnings outside the target window across those two recordings. This establishes that the two pairwise hits survive replay from frame zero in these specific videos. It gives very little information about generalization.

## Sampling and decisions

The CPU pilot used the two shortest eligible full Re-DID recordings and the two shortest full UBI controls from the previous external diagnostic manifest, with source ID breaking duration ties. The plan was written before inference. This convenience sample reuses known recordings and overrepresents past successes. Both fights were already among the five cropped-context pairwise hits. In the same two old excerpts the selected RGB head hit one and ST-GCN hit neither.

Each source was authenticated and decoded from zero to EOF. Track, pose, window and alarm state ran across each recording. The existing benchmark uses a 0.4-second decision step, quality masks, recorded-video poses and 8-frame causal RGB windows. Each policy used its frozen threshold and the existing replay implementation. Contact timestamps went into scoring the warnings. The clip start and end for inference came from the media boundaries. No fitting, threshold selection or test media access was required.

| Frozen policy | Timely hits / 2 | Other warnings on fight videos | Alarms / 32 benign seconds | Usable decisions on fight videos |
|---|---:|---:|---:|---:|
| Default ST-GCN onset | 0 | 0 | 1 | 11/149 |
| Development-selected mean ranking | 2 | 4 | 0 | 143/149 |
| Exploratory pairwise | 2 | 4 | 0 | 143/149 |

The benign controls were two 16-second weak no-fight recordings. A whole-video clock firing once at four seconds would miss both contact windows and alarm twice on the controls. Four unmatched warnings on fight recordings are reported separately because post-contact footage is not verified benign exposure. There is no defensible deployment false-alarm estimate from 32 seconds. Both RGB hits remain inside the target window under the existing one-frame boundary sensitivity check. Tracked-pose coverage differed sharply from RGB score availability, so the observed advantage includes differences in when the pipelines could score.

## Data access and next experiment

The [STCRC supplement](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Wang_Streaming_Video_Crime_CVPR_2026_supplemental.pdf) describes verified precursor-to-event links. The [Penchala et al. preprint](https://arxiv.org/html/2609.40014v1) describes curated risk clips. Searches by acronym and study title, including the GitHub and Hugging Face catalogues, did not establish a downloadable release with the physical-fight labels and source-time mapping needed here. This is a bounded access check. The author requests are saved locally in STCRC_ACCESS_REQUEST_DRAFT.md and PREINCIDENT_DATA_REQUEST_DRAFT.md.

For broader diagnostic evidence, freeze a larger recording set and substantially longer benign exposure before replay. Use fresh source groups and existing explicit supervision before claiming independently validated performance or fitting a new precursor classifier.

## Reproduction

Run from the component directory and supply a fresh output path.

```powershell
$runTag = Get-Date -Format yyyyMMdd_HHmmss
& ..\..\.venv\Scripts\python.exe -B -m src.whole_recording_pilot --out "outputs/whole_recording_$runTag"
```

The completed run is in outputs/whole_recording_pilot_v1/ with the selection plan, media-derived caches, encoder receipt, per-policy score timelines and results.json. The integration run completed and four existing temporal-ranking and frozen-comparison regression tests passed.
