# Can image-plane approach improve first-contact warning?

Component 03 · 19 December 2026 · CPU research study

## Question

Can an estimate of the time until two visible people enter close proximity, combined with changes in the appearance of people, improve first-warning timing? The assessment distinguishes warnings that arrive too early, alerts on no-fight recordings and correct first warnings. It also asks if an alert can be suppressed using a change in human visibility without using the identity of the scene.

[Karamouzas, Skinner and Guy](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.113.238701) studied projected time to collision in pedestrian interactions. Our 2D projection is an experimental cue. A crossing in the image can happen at different depths and a close approach can be benign. The [Re-DID authors](https://loki.disi.unitn.it/~ReDID/) describe first contact and interpersonal space in fight videos. Our endpoint is the first warning with 1–3 seconds of lead, calculated strictly before the first contact. The proposed contribution is a controlled evaluation of the combination with a training-only, masked-person visual direction, including its visibility limits. No claim of being the first is established.

## Procedure

1. Use existing contact boundaries. Take the same samples as the earlier CLIP comparison. Detect with YOLO11n-Pose at 640. Keep boxes with confidence at least 0.16, width at least three pixels and height at least 12 pixels. Recover no missing observations. Require unambiguous mutual matches under a displacement and height-change cost. Reset the association on a gap above 0.65 s, discontinuity or missing match.
2. Use all currently detected pairs. Divide the vector between their box centres by their mean height. Estimate its rate of change using the median of up to four backward measurements. Solve for first entry into an image-plane radius of 0.42 body heights. Record a time cue peaking at 1.8 s, closing speed, sideways speed, visible raised wrists and box expansion. Different feature maxima may come from different people. Single-person expansion can also be caused by camera movement.
3. Reuse the [masked-person teacher](ACTOR_TRANSFER_20261219.md). Subtract a recent within-recording baseline from CLIP embeddings. Project changes onto the teacher direction and two fixed text directions. For each training source, rebuild its teacher without that source. Development and held-out sources receive only the corresponding fitting-fold teacher.
4. Compare geometry, visual change and a joint model with interaction terms. Train each linear head with a first-response loss, a causal smoothing approximation and median confirmation. Target 1.2–3 s for training to allow a 200 ms delivery margin. Score 1–3 s in every evaluation. Select thresholds on four development fights and eight development controls per fold, allowing no development control alarms. Freeze all 15 heads before the paired evaluation.
5. Reuse five recording-separated folds, with 26 Re-DID contact recordings in total. Use two dance controls, 16 Avenue recordings and nine UBI validation negatives once each, totaling 2,697.05 seconds. The locked UBI test set is excluded. These cohorts have been examined previously. Model comparisons are exploratory.
6. Separately replay fold 0 on 20 UT-Interaction activity starts and three CAVIAR walks. UT labels refer to the first annotated kick, punch or push activity. No first-contact recall is inferred from these proxies. [Source and protocol notes](UT_TRANSFER_20261218.md).

## What was observable

| Within the target window | Recordings out of 26 | Decision times out of 127 |
|---|---:|---:|
| Publisher box for at least one participant | 23 | 100 |
| Publisher boxes for both participants | 8 | 28 |
| Both participants annotated now and at the previous sample | 6 | 25 |
| At least one detection matched a participant box | 13 | 50 |
| Two distinct detections matched both participant boxes | 6 | 21 |
| Any person detected | 19 | 77 |
| Any two people detected | 12 | 40 |
| At least one pair associated across samples | 8 | 31 |
| Nonzero projected proximity cue | 7 | 15 |
| Nonzero expansion cue | 4 | 8 |

The first five lines use annotation IDs only in a retrospective audit. A match requires image intersection over union of at least 0.5 at the sampled frame. Missing boxes do not establish absence. Two visible people need not be the actual participants. The last two lines are measures of feature availability, not warning recall.

[Visibility by source](outputs/approach_20261219/visibility.csv) · [Frozen checkpoint hashes](outputs/approach_20261219/forecast/frozen.json)
## Results on the same 53 evaluation sources

The primary joint model **did not improve first-warning recall** over V1. It triggered 11 control alarms. All three new models and V1 hit different recordings. The joint model's timely first warning on 005 led contact by 1.48 seconds. V1's one success was 020. The movement-only and visual-change models scored on 023 and 009 respectively.

| Model | Timely / 26 | Recall | Early / late / silent | Control alarms | Per hour | Total alarms earlier than target |
|---|---:|---:|---:|---:|---:|---:|
| Frozen V1 | 1 | 3.85% | 8 / 0 / 17 | 0 | 0.00 | 36 |
| Geometry | 1 | 3.85% | 9 / 1 / 15 | 20 | 26.70 | 14 |
| Visual change | 1 | 3.85% | 4 / 1 / 20 | 12 | 16.02 | 5 |
| Joint model | 1 | 3.85% | 9 / 0 / 16 | 11 | 14.68 | 10 |

The geometry branch includes both growth of a single person and pairwise motion. Its one success on 023 had no linked pair in the target interval. This gives no basis for claiming that extrapolation of two people predicted their contact. Every model scored 0/20 on the external UT activity-start comparison. The joint model gave 12 premature warnings and two alarms on the 121.8 seconds of CAVIAR walking footage.

[Primary results](outputs/approach_20261219/forecast/results.json) · [Source-by-source table](outputs/approach_20261219/forecast/paired.csv) · [Independent replay audit](outputs/approach_20261219/forecast/audit.json)

## Secondary question after inspecting those results

Can a change in visible human presence reduce spurious responses? Sum the two highest confidence-weighted person-box heights divided by image height. Compare the highest value across the latest two samples with the preceding median within the last five seconds. Require at least two earlier observations. Clear the buffer across cuts and gaps. The check can respond to walking, zoom and detector fluctuations. It does not establish intent or approach by the same person.

The previously explored three-model combination emitted 51 control alarms when the original scene filter was removed. A replacement rule requiring a rise greater than 0.10 reduced that count to 15, with one timely first warning. The less restrictive positive-rise check on V1 gave 2/26 timely warnings, 4 premature and 20 silent, with zero control alarms. Both successes came from fold 4. The policy can reject an early alert and make a later one the first emitted alert. We applied it causally to frozen streams, with no access to boundary times. [All 20 sensitivity settings](outputs/approach_20261219/support/results.json)

### Two model outputs combined in replay

An exploratory policy accepts the earlier eligible warning from V1 or the previously trained participant-change model with its motion filter. It requires a positive rise, then a shared five-second cooldown. The branches use their original individual cooldowns. The streams are paired by source and fold. No static scene classifier decides admission. Model scores may still contain contextual bias.

| Admission rule | Timely / 26 | Early / late / silent | Control alarms | UT timely / 20 | CAVIAR alarms |
|---|---:|---:|---:|---:|---:|
| Positive rise | 4 | 7 / 0 / 15 | 3 | 0 | 1 |
| Also above the recent 95th percentile | 2 | 5 / 1 / 18 | 3 | 0 | 0 |
| Also rising CLIP text contrast | 3 | 7 / 0 / 16 | 3 | 0 | 1 |
| Both restrictions | 1 | 4 / 1 / 20 | 3 | 0 | 0 |

**The 4/26 result is 15.38% nominal recall at 4.00 alarms/hour.** There were 16 additional alerts before the target window across 847.31 seconds of early footage within fight recordings. The new policy gained four timely recordings and lost V1's one success. The two-sided paired sign test is descriptive, p = 0.375. Both models were reviewed repeatedly on this small cohort. The result is hypothesis-generating. No independent accuracy gain has been shown.

| Re-DID recording | Lead in recorded time | Fold |
|---|---:|---:|
| 005 | 1.069 s | 1 |
| 010 | 1.400 s | 0 |
| 016 | 1.433 s | 4 |
| 018 | 1.414 s | 4 |

A fixed 200 ms delay reduces timely hits to 3/26. At 500 ms, none of these first warnings meet the lead requirement. These are simulated delays. The combined policy replays stored model outputs. Runtime latency of a live dual system has not been verified. The [streaming command](src/approach_replay.py) runs the separately trained geometry, change or joint head. Its joint replay on 010 was silent. [Dual replay and timing audit](outputs/approach_20261219/dual/results.json)

## Additional weak-negative exposure

After freezing the two streams, we checked 29 more UBI validation excerpts from 29 distinct leakage groups outside the main control set. These excerpts have been used in other project experiments. They were absent from the current fit, development and paired comparison. The 1,064 seconds of weak negative footage are counted separately. V1 used its existing CPU features. Participant change used the same decision times. For efficiency, the extra check decoded YOLO observations only for the five seconds up to each proposal. All alarms on these weak negatives were counted as apparent false alarms. Fold 0 was fixed before scoring.

| Model | Alarms | Per hour |
|---|---:|---:|
| V1 | 1 | 3.38 |
| Participant change with motion filter | 4 | 13.53 |
| Positive-rise late fusion | 5 | 16.92 |

[Extra roster](outputs/approach_20261219/extra/protocol.json) · [Full results](outputs/approach_20261219/extra/results.json)

**Decision. Keep the original default checkpoint and operational settings.** The primary model did not improve recall. The secondary fusion exceeded 13.33% in recorded time but missed the false-alarm target of 2.29 per hour on both control sets. The increase in candidate volume did not generalize to UT activity timing. The next research priority is to distinguish near approaches from ordinary motion using matched, outcome-labelled interactions, with cameras held out and independent evaluation after latency. The current evidence supports a study of observability and model failure modes, with no verified general-purpose CCTV prediction claim.

**Raw demonstration.** The [joint model on 005](outputs/approach_20261219/raw_005.json) emitted one candidate at 13.276 seconds. The published boundary is 14.759 seconds. Computing that observation and decision took about 124 ms in a single run, excluding video delivery and notification. The pre-contact result matches the frozen replay. This is a selected example, separate from the two-stream replay.

**49 targeted tests passed.** They cover geometric crossings, ambiguous matches, scene changes, prefix consistency, visibility checks, first-alarm scoring, controls, the new transfer comparison and earlier C3 experiments.
## Verification and reproduction

The streaming scorer reproduced the offline warnings on 10,803 sampled decisions for each head. Maximum absolute score differences were below 1.2 × 10⁻¹⁵. These checks use cached observations and CLIP codes. This is implementation consistency evidence. No live operator alert was enabled. The [raw 010 output](outputs/approach_20261219/raw_010.json) is an additional decode-to-score check.

Run from the repository root in PowerShell. Select an output filename that does not yet exist.

```powershell
Set-Location components/c3_aggression_detection
$py = "../../outputs/c3_cpu_runtime/python311/python.exe"
$path = "outputs/first_contact_full_v1/redid/pos_005_small.avi"
$out = "outputs/approach_20261219/demo_$(Get-Date -Format yyyyMMdd_HHmmss).json"
& $py -B -m src.approach_replay $path --fold 1 --mode joint --out $out
(Get-Content -Raw $out | ConvertFrom-Json).warnings
& $py -B -m src.approach_forecast --evaluate
& $py -B -m src.approach_audit
& $py -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```

The commands require the original C3 runtime, data and prior frozen caches. All scripts use local paths and preserve unrelated files. To rebuild in a clean copy with those dependencies present, run the following in order. The fitting stage creates a fresh forecast folder and will refuse to overwrite the existing study.

```powershell
& $py -B -m src.approach_inputs
& $py -B -m src.approach_visibility
& $py -B -m src.approach_forecast --fit-only
& $py -B -m src.approach_support --freeze
& $py -B -m src.approach_forecast --evaluate
& $py -B -m src.approach_audit
& $py -B -m src.approach_support
& $py -B -m src.approach_dual
& $py -B -m src.approach_extra
& $py -B -m src.approach_replay outputs/first_contact_full_v1/redid/pos_010_small.avi --fold 0 --out outputs/approach_20261219/raw_010.json
```
