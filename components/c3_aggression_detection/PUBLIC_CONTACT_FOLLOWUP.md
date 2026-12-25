# Component 03 | Follow-up on first contact data, 16 December 2026

No additional independently usable recordings were confirmed. No training, new annotations, new V1 inference or changes to the locked split or checkpoints.

* [Viterbo2025-1.0](https://zenodo.org/records/19171396) is the most promising new lead. The staged RI class begins at the first push or start of hand-to-hand fighting. Six operators aligned their instructions in preliminary trials. The reported agreement criterion applies to those trials, not an independent timestamp audit. Other assault classes use a different start definition. Section E describes a future repository. The single Zenodo file was the paper (MD5 8aeb48ced4c3db1c9ebcd5e6936d25e1). Searches for Viterbo2025 yielded only this record on Zenodo and no entries via Hugging Face datasets or DataCite. If released, verify recording lengths, label alignment and distinct incidents across cameras before inclusion.
* [Toulouse](https://zenodo.org/records/3697806) supplied 25 and 24 video annotation JSON files. Both ZIP hashes matched. Object fields were category, details, id, tbbox and visible_times. No documented first fight contact field was identified. Camera views do not constitute independent incidents.
* [Bus Violence](https://zenodo.org/records/7044203) has 1,400 clips with binary labels and at most 48 frames at 25 fps, or 1.92 seconds.
* [Crime Detection Dataset](https://zenodo.org/records/8246627) reuses multiple datasets including UBI-Fights. Independence and first-contact timing were unconfirmed.

[Read-only check](audit_public_contact_sources.py) ran successfully with Python and pypdf, checking both Toulouse archives and the Viterbo paper in memory. Text matches are a screening aid only.

Previous [UBI results](UBI_LABEL_RECONCILIATION.md) use segment starts. V1 recorded 0/15 and 2 false alarms over 3,144 seconds. Crossfit recorded 2/15 and 14 over the same duration. Neither estimates verified first-contact recall. [Re-DID](C3_CONTACT_EVIDENCE.md) has no unused full-window cohort locally.
