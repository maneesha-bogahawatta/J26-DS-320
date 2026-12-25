# Component 03 validation correction

16 December 2026

**Verified first-contact recall is unavailable.** The validation records contain zero independently verified contact times. Reporting 0% would incorrectly imply that verified events were measured and missed.

## What was checked

The read-only [reconciliation](src/ubi_label_reconciliation.py) matched the three archived model results by recording, time range and weak onset. All 75 validation IDs had distinct project leakage groups. Each source annotation length matched its video header frame count. All 15 first positive frames agreed with the publisher export and archived segment times to one microsecond. All 60 controls contained only zero frame labels. These checks establish agreement with the files. They cannot establish whether an annotator marked the actual first contact.

Only one of the 15 positive records spans its entire video. The other 14 start at time zero and extend through the first labelled segment start. The no-fight observations include 20 complete recordings (2,128 seconds) and 40 excerpts (1,016 seconds). The pooled rate uses the total 3,144 seconds. The two subsets contain different recordings and cannot establish a causal effect of trimming.

| Archived model | Timely first warning vs weak segment start | Complete controls, count and rate/h | Excerpts, count and rate/h | Combined rate/h |
|---|---:|---:|---:|---:|
| V1 | 0/15 (0%) | 1 (1.69) | 1 (3.54) | 2.29 |
| Crossfit | 2/15 (13.33%) | 7 (11.84) | 7 (24.80) | 16.03 |
| Pool | 0/15 (0%) | 0 (0) | 0 (0) | 0 |

Pool was silent on all positive records. The earlier aggregate arithmetic stands. This is an exploratory comparison on previously examined data. No weights, original annotations, locked test media or dashboard settings were changed. See the [saved output](outputs/ubi_reconciliation_20261216.json). Six reconciliation tests and four existing provenance tests passed.

## Additional independent data screening

* [Hi4D](https://yifeiyin04.github.io/Hi4D/) documents contact on human meshes. No independent first-fight-contact event clock in continuous CCTV was established.
* [Harmony4D](https://huggingface.co/datasets/Voxel51/Harmony4D) provides multi-view human interaction data. The reviewed documentation did not confirm first fight contact timestamps.
* [BodyContact4D](https://yohanshin.github.io/bodycontact4d.github.io/) measures environmental contact.
* [PaSBench-Video](https://aclanthology.org/2026.emnlp-main.1881.pdf) provides risk and accident times. Its documented domains do not establish a first-contact cohort for physical fights.

No additional qualifying cohort was confirmed. Keep [Re-DID](C3_CONTACT_EVIDENCE.md) separate as previously inspected evidence. The complete three-second subset has no unassigned recordings. Do not pool it with UBI and call the result independent.
