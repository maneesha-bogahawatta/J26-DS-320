# How much does knowing the future interaction location help?

Component 03 · 19 December 2026 · CPU study

**Main finding.** Using the location of a future interaction to select people in earlier video can inflate the apparent ability to anticipate it. On the same UT observations, the score for person detail fell from 74.67% to 58.33% when localization was left to the detector. These are ranking measurements. In a separate contact-timing study, an adapted filter gave 3/26 timely warnings and four control alarms in 62.68 minutes. The current evidence does not support deploying it.

## 1. Action supervision and the localization check

The [UT-Interaction release](https://cvrc.ece.utexas.edu/SDHA2010/Human_Interaction.html) provides activity intervals and interaction rectangles in two camera settings. We used the 162 workbook rows in 20 continuous sequences, including additional actors. Kicks, punches and pushes were compared with handshakes, hugs and pointing. No manual labels were added. These are staged action categories. Their start times do not identify first contact. UT is now a training source for this experiment and cannot double as an independent deployment test.

The detector finds people in a frame. Pick the strongest person by height times confidence and at most one nearby person of comparable scale. Construct a square crop. Apply a second view with strong blur inside the selected boxes. Compare frozen CLIP representations of the original crop, blurred crop and their difference (detail). Blur can change boundaries, preserve pose and leave other people visible. It cannot isolate intent.

- During the activity, sample at one quarter and one half of the interval. Before it, sample 1.8, 1.4 and 1.0 seconds before the annotated start. Reject earlier samples that coincide with another annotated action. Average available views per activity.
- Train linear pairwise rankers by contrasting different activity classes inside each recording. Each recording with both classes gets equal weight. Train on one camera setting and score the other, then reverse. Score the fraction of action pairs ordered correctly within each recording, allowing half credit for ties. Report the unweighted mean across recordings with both classes.
- In the assisted condition, the publisher's future action rectangle restricts the detector candidates. In the blind condition, use every detection in the frame, without the rectangle. Refit under each condition. Both conditions use the same 259 frame–activity observations covering 99 activities (53 physical and 46 comparison). Seventeen sequences contribute opposing pairs. This selection still uses known action times and assisted coverage, so it cannot measure a continuous warning system.

| View | During activity, assisted | Before activity, assisted | Before activity, blind |
|---|---:|---:|---:|
| Original | 95.76% | 77.61% | 58.66% |
| Detail | 92.79% | 74.67% | 58.33% |
| Blurred | 75.09% | 70.59% | 61.27% |

For detail, assistance helped 13 sequences, tied on two and hurt on two. The blurred image scored higher than detail in the blind setting. This weakens the case that body detail alone captures a useful precursor. The comparison measures the combined effect of changing localization in training and scoring. It cannot distinguish a wrong actor from an actor outside the visible region.

[UT results](outputs/interaction_20261219/models/cross_scene.json) · [Matched localization comparison](outputs/interaction_20261219/blind/comparison.json)

## 2. Does any of this transfer to first contact?

Keep the [existing five-fold protocol and proposals](APPROACH_TIMING_20261219.md). Test 26 Re-DID recordings with publisher contact times, 27 main controls (2,697.05 s) and 29 additional UBI validation negatives (1,064 s). Use the original fold for each source and fold zero for the extra controls. The main controls are two dances, 16 Avenue recordings and nine UBI validation negatives. The UBI controls are weak negatives. These cohorts have been used in earlier experiments. No locked UBI test material was used.

For each visibility-rise proposal use the strongest eligible group from the current or immediately preceding sample within 650 ms and the same shot. Withhold the alert when neither frame supports a crop. A five-second cooldown applies. All 26 contact recordings count. Only the **first** emitted alarm earns credit if it leads contact by 1–3 seconds. A filter cannot recover an event with no proposal. Five recordings had any in-window rise proposal, including one already flagged prematurely. This limits a pure veto to at most 5/26 on the observed proposal stream.

**Direct transfer.** Fit UT rankers on both scenes and use the median training-sequence midpoint for each decision. The primary active-detail filter scored 1/26 and rejected all premature warnings. The pre-activity detail filter was entirely silent on this stream.

**Follow-up adaptation.** In each C3 fit fold, sample up to three visible observations 1.2–3 seconds before contact and up to six earlier observations, favouring increases in visible human size. Fit on relative differences within each recording. Eleven or twelve recordings per fold had observations on both sides. Combine four UT projections (active and pre, original and detail) with the crop difference. Use only fitting sources for scaling. Raise the decision level to at least the median of peak scores for fitting sources with only negative samples, which can include poorly observed fight recordings. No evaluation identifiers or event times enter the monitor. This exploratory follow-up was motivated by the direct-transfer failure.

| Approach | Timely first / 26 | First too early | Total premature alarms | Main alarms (per hour) | Extra alarms (per hour) |
|---|---:|---:|---:|---:|---:|
| V1 | 1 (3.85%) | 8 | 36 | 0 (0.00) | 1 (3.38) |
| Visibility rise | 4 (15.38%) | 7 | 16 | 3 (4.00) | 5 (16.92) |
| Direct active detail | 1 (3.85%) | 0 | 0 | 1 (1.33) | 1 (3.38) |
| Direct active original | 3 (11.54%) | 3 | 4 | 2 (2.67) | 3 (10.15) |
| Adapted combined filter | 3 (11.54%) | 2 | 2 | 1 (1.33) | 3 (10.15) |

Adaptation reduced premature alarms from 16 to 2 relative to visibility rise. It also dropped the timely warning on 016. Relative to V1, it gained 005, 010 and 018 and lost 020. Twenty-one contact recordings were silent. The four alarms across both control sets imply **3.83 per hour** compared with V1's **0.96 per hour**. This descriptive pooled rate combines different recording types. Neither recall above 13.33% nor a pooled rate below 2.29 per hour was reached by the adapted model.

[All direct comparisons](outputs/interaction_20261219/paired/comparison.csv) · [Proposals](outputs/interaction_20261219/paired/proposals.csv) · [Adapted comparisons](outputs/interaction_20261219/adapt/study/comparison.csv) · [Per-source results](outputs/interaction_20261219/adapt/study/results.json)

## 3. Timing and verification

A [two-frame CPU monitor](src/interaction_monitor.py) replayed decoded video around all 29 incoming proposals. It scored 25 and withheld four for missing observations. Its alarm lists matched the offline outputs across the 82 sources, including sources with no proposals. This verifies the filter against the stored upstream outputs. It does not time the detector, decoding, upstream models, transport or dashboard.

Median measured time per scored verification was 68.49 ms and the 95th percentile was 84.28 ms. After this filter's measured overhead alone, 005 fell from 1.069 s lead to 0.987 s. Only 010 and 018 remained timely, giving 2/26 (7.69%). Actual end-to-end lead remains unknown. [Timing evidence](outputs/interaction_20261219/adapt/study/clock_1797645787989569400/stats.json)

The next research question is whether past-only tracking of several competing pairs improves blind localization compared with picking the most prominent person. Compare against the blurred control and count every missed event. Freeze the method before testing on new, continuous contact-labelled footage. The localization audit is a possible paper contribution. Its originality and generality have yet to be established.

## Reproduce with the existing local data and CPU runtime

From the repository root. The UT archives, workbook, frozen CLIP and detector weights, earlier proposal outputs, local-flow caches and five-fold plan must be present. Generated scores are local research artifacts. Existing outputs are protected against different content. Timing runs create separate directories.

```powershell
Set-Location components/c3_aggression_detection
$py = "../../outputs/c3_cpu_runtime/python311/python.exe"
& $py -B -m src.interaction_views
& $py -B -m src.interaction_rank
& $py -B -m src.interaction_blind
& $py -B -m src.interaction_replay extract
& $py -B -m src.interaction_replay evaluate
& $py -B -m src.interaction_examples
& $py -B -m src.interaction_adapt fit
& $py -B -m src.interaction_adapt evaluate
& $py -B -m src.interaction_monitor
& $py -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```

70 targeted tests passed in 16.73 seconds. The new tests cover the time windows, same-shot selection, ranked pairs, fold isolation, missing data, cooldowns and an independent recount. No change to the default checkpoint or shared dashboard.
