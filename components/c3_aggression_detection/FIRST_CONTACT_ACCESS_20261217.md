# First-contact data check | 17 December 2026

No new real CCTV cohort with independently verified first physical fight contact and accessible training material was established. No annotations, new training, inference or scores were generated. Previous anomaly starts were excluded.

## New lead

[Xentim public sample](https://huggingface.co/datasets/xentim/violence-detection-sample/tree/ee9f8975426c8ab39a437f08b1c6f3079453b64c) documents a first-contact field in data/index.csv. The sample is synthetic skeleton data without RGB. It is advertised for internal evaluation only. The public metadata and README were retrieved. The data request returned HTTP 401. No contact values, recording lengths, usability for a three-second window or training permissions were verified. No personal details were submitted.

The [metadata](data/xentim_public_20261217/metadata.json) lists 288 sequence JSON files. Grouping filename prefixes before the double underscore yields 24 events, each with 12 views. There are 15 fight-prefixed and 9 negative-prefixed groups. Those are filename counts only. They are not verified eligible events. Multi-view copies cannot count as independent events. A synthetic pilot would require separate reporting from real CCTV.

## Additional checks

* [LIMU](https://limu.ait.kyushu-u.ac.jp/~resource/dataset/en/interaction_dataset.html) describes acted interaction categories. A verified first-contact field was not established.
* [VAU-Bench](https://huggingface.co/datasets/7xiang/VAU-Bench) includes event descriptions. No consistent first-contact convention was verified.
* [Viterbo2025](https://zenodo.org/records/19171396) still yielded the paper record only in the Zenodo name search.
* [Re-DID local review](C3_CONTACT_EVIDENCE.md) already accounts for all 26 full-window recordings. No fresh independent split was claimed.

[Registry log](outputs/contact_registry_retry_20261217.json). Several DataCite requests returned 503. The search is not exhaustive. The two target metrics remain unmeasured on a new eligible dataset.
