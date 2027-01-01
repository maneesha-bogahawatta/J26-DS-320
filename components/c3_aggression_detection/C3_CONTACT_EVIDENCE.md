# Component 03 | Can a first warning be validated before physical contact?

16 December 2026 · Local CPU audit · Recorded video research

**Decision** Keep the existing research prototype. No reviewed result supports a reliable 1–3 second warning. No new annotation, training, operational alert, test-set access or default-model change was made in this audit.

## Evidence from the project

The [corrected replay](FIRST_ALARM_RESEARCH.md) recorded an in-window warning on 3 of 6 complete Re-DID fight videos. Zero of the six first warnings were in the interval. A later repetition cannot count as a timely first warning. These recordings were already examined.

The [separate UBI comparison](CPU_SEQUENCE_RESULTS.md) used approximate segment starts and 52 minutes 24 seconds of control footage. Crossfit reached 2/15 with 14 false alarms, V1 reached 0/15 with two, and the new pooled model was silent. These results cannot establish first-contact recall. The [paired study](PAIRED_RESEARCH_METHOD.md) did not establish timing specificity.

## Dataset decision

The [Re-DID paper](https://loki.disi.unitn.it/~ReDID/ICIP_CameraReady.pdf) and [publisher](https://loki.disi.unitn.it/~ReDID/) define the interaction boundary using contact. This is the closest timing match among the checked local resources. It gives no independent label for early intent. A first interaction boundary may differ from a first harmful strike.

The new [machine-readable audit](outputs/recording_evidence_20261216/audit.json) checked all 30 local fight AVIs. It compared stream length with sequential frame reads, publisher interval clocks with the AVI timebase, file hashes, and sampled visual similarities. The 73 fight intervals belong to 30 recordings. All 30 hashes differed, frame counts agreed, and the recorded starts matched the existing frame-to-seconds convention. This tests conversion consistency only. No pair had five consecutive matching one-second samples under the screen. Alternate edits and recordings of the same event remain possible.

| History before first publisher contact | Recordings | Prior allocation |
|---|---:|---|
| At least 3 seconds | 26 | 16 fit, 4 development, 6 replay |
| At least 1 but under 3 seconds | 1 | Unassigned, pos_011 |
| Under 1 second | 3 | Unassigned, pos_004, pos_012, pos_014 |

This explains the earlier count of 27 with **some** target coverage. No unused recording has **full** coverage. A recording with 2.86 seconds can still support partial observation. Report that separately. Avoid substituting later contacts or treating clips from the same source as new trials.

## Focused literature review

| Evidence | Relevance |
|---|---|
| [Pre-Fight Detection, BEHAVE](https://www.inf.ed.ac.uk/publications/online/1382.pdf) | Pre-fight recognition has prior work. That goal alone is insufficient for a novelty claim. |
| [Ganesh, 2026 preprint](https://arxiv.org/html/2608.27879v1) | Recording provenance can confound pre-event comparisons. Document source overlap and include within-recording comparisons. |
| [Penchala et al., 2026 preprint](https://arxiv.org/html/2609.40014v1) | The 443 curated examples address selected-clip risk classification. The reported 91.21% accuracy is not first-warning recall. |
| [Wang et al., CVPR 2026 supplement](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Wang_Streaming_Video_Crime_CVPR_2026_supplemental.pdf#page=4) | Broad crime anticipation tasks. A public first-contact subset suitable for this study remains unconfirmed. |
| [VA30 research repository](https://github.com/nathangamache/violence_anticipation) | Different 10–30 second endpoint. Its metadata does not include the footage. See the [local inventory](VA30_LOCAL_ACCESS.md). |
| [Dyadic street fight study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11664032/) | Relevant pre-contact duration, but the authors withhold footage for privacy. |

## Proposed contribution and validation protocol

**Research question** How much apparent success disappears when repeated warnings, incomplete observation and reused recordings are accounted for together?

Report three paired quantities on the same recordings. First, the fraction with any timely warning. Second, the fraction with a timely first warning. Third, the difference between those fractions, with counts of recordings that lacked a full observation period reported separately. Retain silent cases. This is a proposed evaluation contribution. Priority over existing work is unproven.

For an independent study, register source IDs and eligibility before inspecting outcomes. Require existing publisher contact timestamps and full recordings with uncontaminated observation history. Keep partial observations separate. Include unrelated long control recordings, report total time and alarms per hour, and compute uncertainty by independent source. For live claims, record actual delivery time separately from video time. Preserve a negative result if no qualifying independent source is available. No matching public release with both independently marked precursors and first contact was confirmed in this review.

## Reproduction

From the repository root in PowerShell, run the tests below. The audit refuses to overwrite its saved evidence. Use a fresh output folder for a repeat.

```powershell
Set-Location .\components\c3_aggression_detection
$python = '..\..\outputs\c3_cpu_runtime\python311\python.exe'
& $python -B -m unittest discover -s tests -p test_recording_evidence.py -v
& $python -B -c "from pathlib import Path; from src.recording_evidence import run; run(Path('outputs/recording_evidence_repeat'))"
```

Four unit tests passed for repeated intervals, partial coverage, malformed timestamps and shifted visual matches. The complete local audit ran successfully.
