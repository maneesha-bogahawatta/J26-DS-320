# Component 03 automatic annotation export

The batch imports the complete official Re-DID annotation archive and produces
an annotation inventory for every UBI-Fights train and validation recording.
It leaves the locked test recordings and existing annotation versions in place.

## Re-DID

The export contains **124 publisher intervals across 59 annotation files**.
These comprise 73 fight intervals, 10 separating intervals and 41 dancing
intervals. The publisher defines a fight interval start as the first contact
between its participants. First-contact timestamps for **all 30 fight videos**
are exported in both original frame numbers and seconds. The script derives FPS
from the released AVI headers and cross-checks it against the eight existing
local videos. Dancing entries retain frame numbers because the linked fight
video archive provides no dancing media timebases. These are original
publisher annotations. [Re-DID release](https://loki.disi.unitn.it/~ReDID/)

## UBI-Fights

| Output or outcome | Count |
|---|---:|
| Train and validation sources in the inventory | 932 |
| Sources with published fight intervals | 175 |
| Sources with a publisher no-fight label | 756 |
| Sources with a conflicting weak label | 1 |
| Fight recordings with enough prehistory for the cue scan | 116 |
| Additional no-fight controls with previous scan evidence | 19 |
| Recordings with automated cue proposals | 67 |
| Automated cue proposals | 351 |
| Fight sources lacking sufficient prehistory | 59 |
| Newly verified UBI first-contact labels | 0 |

The cue pass reused 117 previously scanned windows and 14 raw pose caches,
then ran four new video scans. It uses at most the five seconds before the
first UBI published fight start. That timestamp remains publisher onset data.
The v4 approach and arm-motion heuristic can propose cues on normal videos.
Four no-fight controls yielded proposals. A missing proposal provides no
confirmation of absent aggression. The JSON retains the proposed timestamps,
supporting signals and method alongside an explicit provisional status.

## Files and reproduction

- [Re-DID first-contact source CSV](outputs/first_contact_annotations_v2/redid_publisher_sources.csv)
- [Re-DID interval CSV](outputs/first_contact_annotations_v2/redid_publisher_intervals.csv)
- [UBI publisher labels CSV](outputs/first_contact_annotations_v2/ubi_publisher_labels.csv)
- [UBI provisional cue index CSV](outputs/first_contact_annotations_v2/ubi_provisional_index.csv)
- [UBI provisional cue evidence JSON](outputs/first_contact_annotations_v2/ubi_provisional_cues.json)
- [Batch summary](outputs/first_contact_annotations_v2/summary.json)

```powershell
Set-Location 'C:\Users\Kulanjana\Downloads\J26-DS-320\components\c3_aggression_detection'
$annotationTag = Get-Date -Format yyyyMMdd_HHmmss
& ..\..\.venv\Scripts\python.exe -B -m src.batch_contact_annotations --redid-timebases outputs/first_contact_annotations_v1/redid_avi_timebases.json --out "outputs/first_contact_annotations_$annotationTag"
```

The benchmark's Colab model comparison remains a separate experiment. Its input
bundle still contains the original eight fully available Re-DID clips. This
export adds contact metadata for the other 22 fight recordings without claiming
inference results for those sources.
