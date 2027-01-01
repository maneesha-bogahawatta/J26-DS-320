# First-contact source check, 16 December 2026

The requested experiment needs downloadable physical-fight recordings with a documented first-contact time, enough preceding footage to assess a full 1–3 second window, and independent control footage for paired V1 comparison. Existing publisher labels are acceptable. No new manual annotations were requested.

| Source reviewed | Finding |
|---|---|
| [Intergroup violence in bursts](https://www.frontiersin.org/journals/physics/articles/10.3389/fphy.2026.1853069/full) and [OSF](https://osf.io/f25nq/) | The study used 42 videos. The public data folders listed 85 extensionless coding files, one Excel summary and ConflictData.txt. I could not confirm matching video files in the release. |
| [CHI3D annotation paper](https://mihaifieraru.github.io/publication/fieraru_2020_cvpr/Fieraru_2020_CVPR.pdf) | Annotators selected one frame with contact. Its position as the first contact is unspecified. |
| [NTU CCTV-Fights](https://www.ntu.edu.sg/media/docs/librariesprovider106/publications/video-analytics/detection-of-real-world-fights-in-surveillance-videos.pdf) | The published annotation rules extend segment edges by several seconds. |
| [Surveillance fight dataset](https://github.com/seymanurakti/fight-detection-surv-dataset) | Two-second samples cannot contain the complete three seconds preceding contact. |
| [VA30](https://github.com/nathangamache/violence_anticipation) | AI-reviewed event starts have unresolved cases. Source videos require separate acquisition. |

The local [Re-DID audit](C3_CONTACT_EVIDENCE.md) found no unassigned full-window recordings. This search did not confirm a replacement. No candidate was trained, no locked footage was accessed, and no proxy was promoted to verified first contact.

## Historical comparison only

Recomputed on CPU from the saved UBI records in `outputs/crossfit_cpu_v1/comparison.json`. Both runs cover 15 segment starts and 60 control clips totalling 3,144 seconds. These are proxy results. No new inference was run.

| Archived model | First warning in 1–3 s | Recall | False alarms | Per hour |
|---|---:|---:|---:|---:|
| V1 | 0/15 | 0% | 2 | 2.29 |
| Crossfit | 2/15 | 13.33% | 14 | 16.03 |
