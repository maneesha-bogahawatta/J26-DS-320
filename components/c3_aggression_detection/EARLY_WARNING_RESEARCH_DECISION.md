# Can two-person movement support a warning before contact?

9 December 2026 · Scope: continuous CCTV, physical fights, past observations only, 1–3 seconds before first contact. The decision after this review is to retain the current model and change how the research hypothesis is tested.

## What the existing diagnostic measures

The Re-DID comparison prepares short excerpts starting up to 6.5 seconds before publisher contact (`src/compare_first_contact.py`). A retrospective negative control emitted one warning four seconds after the start of **every** excerpt. It hit 25/26 contacts in the target interval. Placing the same timer four seconds after original video start hit only 2/26. This calculation uses timestamps and requires no model or images. It was designed after inspecting the crop construction. It also emitted 42 alarms on 1,032 control seconds (146.51/hour). It is a benchmark sanity check, not a candidate for deployment.

The existing exploratory pairwise trial emitted 5/26 timely warnings and one control alarm (3.49/hour). The control exposes an advantage available to any time-position rule. It does not establish that this specific model learned that shortcut. On 25 recordings with usable scores in both intervals we compared every raw score 1–3 seconds before contact with every raw score more than 3 and up to 5 seconds before contact in the same recording. Mean source-level fraction of pairs in the expected order, counting ties as half: 0.5524 for the exploratory head and 0.5440 for the development-selected mean-ranking head. The remaining recording lacked one or both intervals of usable scores. This is a descriptive timing contrast on reused data.

## A new CPU experiment with no new labels

Tested a label-independent subtask before investing in the proposed auxiliary forecast head. A small source-weighted linear model predicts the change in distance between the two shoulder centers 0.8 seconds ahead from the preceding two 0.2-second displacement increments. Targets come from observed detector positions. Inputs require the same two tracker IDs in a continuous scene with both shoulders observed throughout the sampled run. Distances are divided by image diagonal. This selects easier visible interactions, and the 2D target can also reflect camera movement. No precursor labels were derived.

Of the existing 115 fitting and 31 development sources, 51 and 23 supplied eligible examples (5,252 and 869 overlapping windows). Evaluation averaged absolute error within each source and then equally across sources. Keeping the current separation gave 0.02169 error, fixed velocity gave 0.03128, and the learned model gave 0.02195. The learned head did not beat persistence. This rejects promoting the particular distance feature as a demonstrated improvement. Richer coordination features remain a hypothesis. No new fight recall or alarm rate can be attributed to this pilot.

## Dataset findings and implications

| Primary source | Evidence inspected | Use for Component 03 |
|---|---|---|
| [Wang et al., CVPR 2026 supplement](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Wang_Streaming_Video_Crime_CVPR_2026_supplemental.pdf) | Human verification distinguishes precursor events from criminal acts and checks event relationships. | Priority candidate. Need the actual release, physical-fight subset, linked video offsets and contact definition. A broad crime reasoning task has a different endpoint. |
| [Penchala et al., 2026 preprint](https://arxiv.org/html/2609.40014v1) | 443 curated pre-incident clips, sound, facial appearance and pose motion. | Direct risk-supervision lead. Public download of the original curated label-to-video map was not confirmed. Risk categories alone cannot measure time to contact. |
| [Yuan et al., UCA official release](https://github.com/Xuange923/Surveillance-Video-Understanding) | Downloaded the original training JSON: 1,165 video IDs, 37 Fighting IDs, 419 caption intervals under those IDs. Every one of the 37 has duration, sentences and timestamps; caption and interval counts agree. | Useful for locating described actions or auxiliary language grounding. Explicit precursor/contact fields are absent in this training schema. Automatically interpreting captions would create provisional labels. STCRC uses overlapping source material, so group original video IDs across corpora. |
| [Dyadic street fight study](https://onlinelibrary.wiley.com/doi/full/10.1002/ab.70017) | 100 videos chosen with at least three seconds before contact; pre-strike gestures studied. Authors explicitly decline to share the data. | Direct evidence for studying observable pre-contact gestures and for comparison with benign gestures. No media acquisition route established. |
| [Aggression in Trains and related corpora](https://www.frontiersin.org/journals/computer-science/articles/10.3389/fcomp.2022.749804/full) | Acted escalating incidents include physical and verbal aggression. The publication gives a request route for TR. | Candidate audio or visual escalation supervision. Obtain the annotation definitions, existing contact mapping and permitted use first. |
| [CONFER](https://ibug.doc.ic.ac.uk/resources/confer/) | Publisher lists 120 political debate clips with continuous expert conflict ratings. | Optional audio transfer or challenging verbal-conflict comparison. Debate conflict cannot supply a physical-contact endpoint. |
| [CAVIAR](https://groups.inf.ed.ac.uk/vision/DATASETS/CAVIAR/CAVIARDATA1/) and [BEHAVE](https://groups.inf.ed.ac.uk/vision/DATASETS/BEHAVEDATA/INTERACTIONS/index.html) | Staged interactions, including meeting, walking and fighting, with publisher annotation files. | Valuable visually similar benign comparisons. The standard releases do not establish the availability of the distinct historical pre-fight annotations. |

## Proposed next system and decision rule

Test whether a **change in the other person's response to a movement** carries more warning information than distance alone. Reuse the existing RCF-Net implementation (`src/response_forecast`), which already compares earlier movement of one person with later observations of the other inside a past-only window. Compare with no-interaction and whole-scene baselines on the same sources. Treat joint visibility and track resets as part of coverage. Aligned sound can be a separate ablation where the recording actually has audio. Include ordinary rapid approaches, animated conversation and physically close benign interactions.

1. Obtain the existing explicit labels and permitted linked media for the physical-fight subset. Audit cue intervals, benign coverage, first contact and source duplicates independently. Keep uncertain boundaries marked. The existing unsent data request is in `PREINCIDENT_DATA_REQUEST_DRAFT.md`.
2. Use complete recordings or chunks determined independently of contact time. Keep warning state continuous across chunk boundaries. Select the threshold, smoothing and cooldown on grouped development data. Fix the acceptable alarm budget before comparing heads.
3. Score fresh source groups once, including missed events due to poor pose. Report 1–3 s event recall, median lead among hits, observed alarms per benign hour, total benign hours, coverage and source-level uncertainty. Compare against both a clock and the existing deployed model at the same operating constraint. Cross-camera fusion requires synchronized views and event-grouped splits.

The strict experiment is blocked on obtainable explicit pre-incident supervision and an independent continuous evaluation cohort. The auxiliary experiment and timing audit are complete. Neither supplies a validated early-warning model.

## Reproduction

From `components/c3_aggression_detection` in PowerShell:

```powershell
& ..\..\.venv\Scripts\python.exe -B -m src.pair_geometry_pilot
& ..\..\.venv\Scripts\python.exe -B -m src.audit_warning_position
```

The raw downloaded annotation file, its SHA256, per-source comparison details and both experiment summaries are under `outputs/early_warning_evidence_audit_v1/`. The existing response-forecast regression suite passed 16 tests in this review. The VAIF PDF generated from the supplied script describes a proposal. The measurements above evaluate only the specified auxiliary pilot and the existing diagnostic.
