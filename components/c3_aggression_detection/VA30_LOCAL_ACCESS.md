# VA30 local availability · 13 December 2026

Downloaded the [public catalog](https://github.com/nathangamache/violence_anticipation/blob/master/benchmark/videos.csv) to outputs/va30_public_catalog_v1.csv. The [data statement](https://github.com/nathangamache/violence_anticipation/blob/master/DATA.md) requires separate source footage. No new video downloads or training.

| Catalog source | Rows | Local check |
|---|---:|---|
| UBI | 973 | 771 local training and 135 validation IDs matched existing files. All 906 local precursor fields were empty. Local locked test excluded. |
| XD | 4,752 | 800 local MP4 basenames matched official test rows. No training matches. |
| UCF | 1,879 | No dedicated UCF video folder in data/dataset. |
| YouTube | 92 | Redacted holdout identifiers. |

Membership checks use names, not content hashes. No video frames were read. The [benchmark](https://github.com/nathangamache/violence_anticipation/blob/master/docs/VA30.md) supplies event intervals. These do not establish explicit pre-incident cues paired with first physical contact. No eligible new cohort confirmed under the project's current definition. No VA30 performance estimate.

See [prior comparison](PUBLIC_PREINCIDENT_SCREEN.md) for archived Re-DID and UBI figures only.
