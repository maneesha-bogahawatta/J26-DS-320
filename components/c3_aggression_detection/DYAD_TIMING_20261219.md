# Selecting the next interacting pair and predicting the first physical contact

Component 03 · 19 December 2026 · Local CPU research study

**Finding.** In a two-scene evaluation, the model selected a future interaction pair on 72.36% of eligible decisions after giving each recording equal weight. It barely separated physical from social interactions (50.88% within-recording ranking). The pair model alone gave zero timely first-contact warnings on Re-DID. Do not promote the model.

## Research question

If multiple people are in view, can a detector identify which two will interact from their recent motion alone? Once it can find them, does the motion reveal whether their next interaction will be physical aggression? These questions require separate measurements. A system that anticipates all close encounters will also flag benign activities.

The proposed research contribution is a reproducible way to test these stages separately with no new manual labels. Attribute a published activity to a pair after the fact for training, learn past-only scores, and test the pair selector, action type and warning clock independently. This study does not establish priority in the literature.

## Supervision and causal inference

1. Reused 1,473 prefix decisions and extended the detector cache to 3,458 decisions across all 20 [UT-Interaction](https://cvrc.ece.utexas.edu/SDHA2010/Human_Interaction.html) recordings. The publisher labels activity intervals and rectangles. A kick, punch or push marks a physical-action class. The alternative classes are handshakes, pointing and hugs. Their activity starts are proxies and differ from physical contact.
2. Follow every plausible pair using YOLO11n-Pose observations and unambiguous mutual matching. Reset history across scene cuts, gaps above 650 ms and lost associations. Do not copy poses between people. For scoring, require a continuing pair with at least one earlier observation. Inputs include normalized separation, relative body scale, hand position when visible, closing speed, projected separation and arm movement. A missing joint can remove information. Track swaps can still occur.
3. For training and retrospective attribution only, let pairs inside an action rectangle vote over the first 1.2 s of that action. Discard uncertain matches and trace the winning pair back through continuous track IDs. This linked 135/162 activities during execution. The links are provisional. They do not establish who initiated aggression. Exclude ongoing and immediate pre-action samples, incomplete future windows and ambiguous upcoming activities from fitting. Training examples are correlated pair observations, not independent events.
4. Learn two regularized linear scores, one for an upcoming interaction and one for physical versus social action. Balance classes and recordings. Multiply these scores and smooth only within the same pair. Values are uncalibrated. A direct physical model and a model omitting motion serve as comparisons.
5. Train on one UT setting and test on the other, then reverse. Separate the two tasks of ranking candidate pairs and evaluating the first emitted warning. The evaluation of warning time includes all 20 recordings. No privileged actor information enters the streaming score.

## What transferred

| Measure | Result |
|---|---:|
| Paired observations during fitting across both settings | 173 physical, 114 social, 503 competing, 3,735 outside the target |
| Decisions with attributed participants and competitors | 124 across 13 recordings |
| Nearest pair, equal recording weights | 22.45% |
| Largest confidence-weighted pair | 43.58% |
| Static model | 64.80% |
| Direct model | 70.63% |
| Two-stage model | 72.36% |
| Physical before social, two-stage score | 50.88% over 17 recordings |
| Physical before unrelated competing pairs, two-stage score | 85.94% over 12 recordings |
| First warning 1–3 s before the first UT physical activity | 0/20, four premature and 16 silent |

The two-stage advantage over the largest pair was 28.79 percentage points. A paired resampling of the 13 recordings gave a descriptive 95% interval of 9.27 to 50.20 points. The advantage over the static model was 7.56 points with an interval of −11.41 to 27.44 points. The bootstrap reused fixed predictions and did not refit the models. The test uses the same automatic track attribution method as training. It can reward associations favoured by the tracker. We cannot infer a validated advantage for motion or reliable intent prediction.

[Held-scene ranking](outputs/dyad_20261219/heads/competition.csv) · [Activity-start outcomes](outputs/dyad_20261219/heads/activity_start.csv) · [Conditional comparisons](outputs/dyad_20261219/audit/separation/diagnoses.json)

## First-contact evaluation

Train the pair heads on UT only. Select the cutoff separately for each existing C3 fold using four development contact sources and eight development controls. Exclude every development control alarm and prefer a higher cutoff only if it improves development timing. Preserve the 26 Re-DID contact recordings, 27 main controls and 29 additional weak controls from the [earlier study](INTERACTION_TRANSFER_20261219.md). The 56 controls span 3,761.05 seconds. All 26 contact sources count even when no pair appears. Only the first warning earns credit. The current benchmark has been examined repeatedly.

| Policy | Timely / 26 | Premature firsts | All premature alarms | Main + extra control alarms | Pooled alarms/h |
|---|---:|---:|---:|---:|---:|
| Frozen V1 | 1 | 8 | 36 | 0 + 1 | 0.96 |
| Two-stage pair | 0 | 0 | 0 | 1 + 0 | 0.96 |
| Pair plus previous adapted filter if no pair is linked | 2 | 1 | 1 | 2 + 2 | 3.83 |
| Motion increment relative to a stationary pair | 0 | 0 | 0 | 11 + 1 | 11.49 |
| Original V1 or actor alarms confirmed by entry or a pair | 3 | 5 | 13 | 2 + 2 | 3.83 |
| V1 confirmed by entry or a pair | 2 | 2 | 8 | 0 + 1 | 0.96 |
| V1 confirmed by entry alone, post hoc | 2 | 2 | 8 | 0 + 0 | 0.00 |

The stationary comparison retained the observed poses while setting their recent motion to zero. Subtracting that score increased false alarms. The confirmation check requires either a rise in pair evidence above both the recent 90th percentile and 0.25, or a visible person in the last two samples after a majority of preceding samples with no detection. It uses at most five seconds in the current shot and at least four samples. A visibility change can be caused by detector failure. The V1-only entry rule was identified after inspecting these results. It gained 016 and 018 but lost 020, with both gains in fold four. Its zero control alarms permit a one-sided 95% Poisson upper bound of 2.87/h under a constant-rate assumption, even ignoring selection bias.

[Direct replay](outputs/dyad_20261219/contact/comparison.csv) · [Motion test](outputs/dyad_20261219/contact/motion/comparison.csv) · [Confirmation rules](outputs/dyad_20261219/contact/confirm/comparison.csv)

## Why lowering the threshold cannot fix this pair score

Across 127 target decisions, the release identified both participants in 28. At least one linked pair was available on 31 decisions from eight videos. A linked pair could match both published people on 20 decisions from six videos. The model selected a match on nine decisions from five videos. The largest pair matched on ten from four. This is a much smaller, less consistent transfer result than the assisted UT measure.

The highest two-stage score inside any Re-DID target window was 0.4234. At least three separate controls peaked higher. On the observed control exposure, fewer than 2.29 alarms/h requires at most two alarms. Any single global cutoff low enough to admit even the highest target score must trigger at least once in each of those three controls. This argument covers only the frozen pair score and policy. No threshold from this retrospective check was applied.

[Per-decision contact audit](outputs/dyad_20261219/audit/targets.csv) · [Limits and paired intervals](outputs/dyad_20261219/audit/results.json)

## Reproduce

Use the existing C3 environment, data, model receipts and earlier study caches. The UBI locked test set remains excluded. No changes to the production checkpoint or dashboard.

```powershell
Set-Location components/c3_aggression_detection
$py = "../../outputs/c3_cpu_runtime/python311/python.exe"
& $py -B -m src.dyad_inputs
& $py -B -m src.dyad_trial
& $py -B -m src.dyad_replay fit
& $py -B -m src.dyad_replay evaluate
& $py -B -m src.dyad_confirm
& $py -B -m src.dyad_motion fit
& $py -B -m src.dyad_motion evaluate
& $py -B -m src.dyad_audit
& $py -B -m src.dyad_diagnosis
& $py -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```

83 targeted tests passed. Checks include track continuity, observation order, same-pair smoothing, future-target isolation, development threshold selection and independent first-warning recounts.
