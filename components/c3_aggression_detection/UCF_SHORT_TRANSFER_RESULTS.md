# Testing 14 additional UCF-Crime recordings

**Do not promote the new model.** V1, Motion Guard and the concept trajectory model all stayed silent in 14 pre-event prefixes. None demonstrated transfer to this activity-onset task. These results cannot measure first-contact recall or false alarms per hour on fresh normal CCTV.

## Sources and boundaries

The selection script downloaded 433,306,639 bytes from the [pinned UCF-Crime mirror](https://huggingface.co/datasets/AllenXeon/ucf_crime/tree/84441ac4fa14521ff8cf2373b53eb0894c3ecd3d). It checked file lengths and SHA-256 against mirror metadata. The roster uses the UCF training list, excludes the test list, previous caption and pilot videos and any first event with a [VA30 correction record](https://github.com/nathangamache/violence_anticipation/tree/master/benchmark/labels_v3). The minimum first-event start in [HIVAU-70k training annotations](https://github.com/pipixin321/HolmesVAU/tree/master/HIVAU-70k/raw_annotations) had to be at least 3 s. No manual labels were added.

Fourteen unique files passed. A screen for three consecutive CLIP similarities above 0.98 to one source in the modelling bank or earlier new prefixes flagged none. This cannot rule out edited copies or overlap with pretraining. All 14 files remain in the analysis. Fighting014's first caption mentions dancing, Fighting028 describes a gun threat and Fighting032 describes an arrival at a counter. These are examples of why the category name and timestamp alone do not establish first physical contact.

## Frozen comparison

Fold zero for all three methods. Full prefixes from frame zero until the first warning or the last decision strictly before the proxy. There were 498 decision points across 196.401 s. The first alarm must occur 1–3 s before that proxy. No changes to the existing dashboard or default checkpoint.

| Model | Timely | Premature | Silent | Clips with a target score |
|---|---:|---:|---:|---:|
| V1 | 0 | 0 | 14 | 14 |
| Motion Guard | 0 | 0 | 14 | 13 for local motion |
| Concept trajectory | 0 | 0 | 14 | 14 |

V1 returned 456 usable scores including 72/72 target ticks. Its encoder reported a missing optional tqdm import but completed all 14 traces. The local motion branch scored 65/72 target ticks. The RGB branch generated no proposals for its final margin check. In the 11 clips with both earlier and target scores for each signal, the target peak exceeded the earlier peak in only three cases per signal. Lowering a global threshold cannot fix the ordering when the earlier peak is larger. This statistic describes the scores and does not simulate the full alert policy.

## Model and development results

The new CPU model projects CLIP features onto ten paired descriptions of confrontation, ordinary interactions and distracting motion. It uses recent values, differences and changes in direction over four observations, resets on cuts and gaps, then requires two successive high scores. Five recording-held folds use a regularized ranking loss over source-level bags, comparing pre-event windows against earlier sections and normal recordings. The threshold is the highest confirmed normal training or development score per fold. No new UCF outcomes enter the model fitting procedure.

| Re-DID development model | Timely / 26 | Premature | Mean control alarms/h |
|---|---:|---:|---:|
| V1 from [paired comparison](BALANCED_PAIR_RESULTS.md) | 1 | 8 | 0.75 |
| Motion Guard | 5 | 3 | 1.79 |
| Concept trajectory | 0 | 1 | 0 |
| Guard plus concept trajectory | 4 | 4 | 1.79 |

These control rates average five runs on the same 68 weak controls with 4,817.05 unique seconds. They cannot be attributed to the new UCF footage. The next data priority is a cohort whose publication distinguishes first contact from activity context. The new clips are now development evidence.

[Source plan](outputs/ucf_short_v1/plan.json) · [Per-recording scores](outputs/ucf_short_v1/comparison.csv) · [Coverage](outputs/ucf_short_v1/comparison.json) · [Model results](outputs/concept_path_v1/results.json)

## Reproduce from Component 03

31 focused tests passed. The download command reuses verified local copies.

```powershell
$py = '../../outputs/c3_cpu_runtime/python311/python.exe'
& $py -B -m src.ucf_short_fetch
& $py -B -m src.concept_path
& $py -B -m src.ucf_prefix_compare guard
& $py -B -m src.ucf_prefix_compare v1
& $py -B -m src.concept_external
& $py -B -m src.ucf_prefix_audit
& $py -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_concept_path.py','tests/test_uca_transport.py','tests/test_va30_alignment.py','tests/test_interaction_prompt_gate.py','tests/test_contrast_player.py']))"
```
