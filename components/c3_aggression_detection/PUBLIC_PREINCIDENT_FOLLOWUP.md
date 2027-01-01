# Additional public-dataset check — 9 December 2026

The user confirmed that **explicit pre-incident labels are required**. Deriving
new future-event targets from fight-onset timestamps is not an authorized
substitute. No additional publicly obtainable dataset meeting that scope was
verified in this follow-up. New training and a new-model comparison remain
blocked; no new performance result is claimed.

## New public candidates inspected

**Simuletic CCTV Aggressive Poses & Fight Detection Dataset:** public, ungated,
CC BY 4.0 synthetic image sample. Downloaded the repository metadata, README,
`data.yaml` and two actual label files at pinned revision
`33a69d9b68e706c7ce9d09d0fd7a9f43fa3835c2`. The repository inventory contains
103 JPEGs, 103 label files and zero video files. YAML defines one class,
`person`, with COCO-17 keypoints. The two inspected files contain four person
rows, each with 56 fields: class, box and 17 keypoint triples. These are pose
annotations, not pre-incident classes, time intervals or contact timestamps.
Its supplied train/validation YAML also points to the same image directory;
that configuration would not establish an independent evaluation split.
[Publisher card](https://huggingface.co/datasets/Simuletic/CCTV_Aggressive_Poses_Fight_Detection_Dataset)

**Surveillance Camera Fight Dataset (SCFD):** publisher describes two-second
fight/nonfight clips. Explicit pre-incident intervals and first-contact
timestamps were not established. Binary short-clip detection labels cannot be
silently substituted for the requested anticipation labels.
[Publisher repository](https://github.com/seymanurakti/fight-detection-surv-dataset)

**SynthBanshee:** open synthetic Hebrew audio-generation software with scene
configs, API-backed rendering and four tracked WAV fixtures. It is not a
released real CCTV pre-incident benchmark. Generating synthetic audio is a
different experiment and would not supply a matched visual-model comparison.
[Publisher repository](https://github.com/DataHackIL/SynthBanshee)

**NTU CCTV-Fights:** official source requires registration, institutional-email
request, supervisor details and approval. It is not an immediate public-download
alternative. The advertised annotations describe fight intervals; they do not
establish a separate precursor-label release.
[Official access page](https://rose1.ntu.edu.sg/dataset/cctvFights/)

The earlier 443-example graded-risk study and gated Xentim source remain
documented in [the preceding audit](PUBLISHED_PREINCIDENT_DATA_AUDIT.md).
Their access limitations have not been resolved by finding unrelated images,
short fight clips or synthetic generator code. This bounded search is not
proof that no matching dataset exists anywhere.

## Comparison status

| Metric | Prior reproduced experimental reference | New model |
|---|---:|---|
| 1–3 s Re-DID recall | 5/26, 19.23% | Not trained |
| Weak-control alarms / 1,032 s | 1 | Not available |

Those reference numbers are from the prior CPU reproduction, not a new
experiment in this follow-up. There is no new-model result to compare. The
default model, all experimental checkpoints, annotations and locked test data
remain unchanged. No code, model-training configuration or dashboard was
modified for these unsuitable datasets.

Evidence: `outputs/public_preincident_followup_v1/` contains the pinned public
repository metadata, downloaded schema/label files, SHA256 receipts in
`simuletic_schema_audit.json` and the strict-scope decision in `decision.json`.
Actual schema checks passed on the two downloaded label files. No additional
regression suite was required for this data/document-only follow-up.

The condition for proceeding is an obtainable release with actual pre-incident
labels and media/source mapping, with usable terms. The existing CPU training
and evaluation modules can then be reused. Until that condition is met, running
a different classifier would not fulfill the requested experiment.
