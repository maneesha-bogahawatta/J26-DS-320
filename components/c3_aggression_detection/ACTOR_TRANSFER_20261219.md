# Component 03 | Can changes around people predict first contact?

19 December 2026 · CPU research experiment · Recorded video only

**Decision. Keep the existing default unchanged.** A new model using changes around people produced three timely first warnings across 26 recordings, compared with one for V1. It also produced three false alarms on 27 controls, all in the same recording. The combined system with the highest apparent recall depends on a scene filter that can separate these particular controls from fight recordings using just the first image. Neither result establishes dependable advance warning.

## Research question and proposed contribution

Does removing the effect of a same-size image edit help transfer information about people from published training boxes to an online model that sees only unmarked video? Does an improvement survive a static-scene control, a strict first-alarm rule, and evaluation of premature alarms in the **same** recordings?

The [Re-DID release](https://loki.disi.unitn.it/~ReDID/) provides first-contact boundaries and person boxes. Its authors studied interpersonal space. They report 25 of the 30 original videos came from dashcams. [Choi et al.](https://proceedings.neurips.cc/paper/8372-why-cant-i-dance-in-the-mall-learning-to-mitigate-scene-bias-in-action-recognition.pdf) and [Li et al.](https://openaccess.thecvf.com/content/ICCV2023/papers/Li_Mitigating_and_Evaluating_Static_Bias_of_Action_Representations_in_the_ICCV_2023_paper.pdf) discuss scene or static shortcuts in action recognition. The proposed contribution here is a specific training comparison and timing audit for anticipation. Priority in the literature has not been established.

## How the prototype works

1. For each training recording, select up to three frames 1.1–2.9 seconds before the first contact using existing publisher boxes for the participants. Across the 26 eligible recordings, 22 supplied 66 usable frames. Each fold uses only 13–15 fitting recordings for this step. Missing boxes are skipped. All 26 recordings remain in evaluation.
2. Create three training views of each selected frame. Keep the original, inpaint the visible participant boxes, and inpaint an equal-area mask translated by half the cropped image width. The shifted mask is a control for editing artifacts and can cover other people. Inpainting does not reconstruct the true hidden scene.
3. Use a [frozen CLIP image encoder](https://huggingface.co/Xenova/clip-vit-base-patch32). For each source, measure how the normalized image embedding changes under each edit. Average each direction across sources. Subtract the shifted-mask direction from the participant direction and normalize. This learns a linear projection with one vote per usable source.
4. At inference, project an unmodified frame and compare against its previous 12 samples. The sigmoid output is an uncalibrated score. The original replay policy smooths it and requires two of three decisions over threshold. A rejected proposal can suppress another proposal during the five-second cooldown. Thresholds use development sources only.
5. Compare the latest three normalized embeddings against up to five earlier samples. Accept the proposal only if its change is closer on average to the three closest fitting event prototypes than to the three closest fitting normal prototypes. No participant boxes, future frames or event times enter the streaming monitor. The input still contains scene information.

## Paired comparison

Five recording-separated folds. The first warning must be 1–3 seconds before the first contact. A later correct warning cannot rescue an early one. The control set consists of two Re-DID dance recordings, 16 Avenue recordings and nine UBI validation negatives, totaling 2,697.05 seconds. The 847.31 seconds of fight footage earlier than the target windows are a separate stress test. No locked UBI test material was used. No new manual annotations were made.

| Policy | Timely / 26 | Recall | Early / late / silent | Control alarms | Alarms/h | All alarms before target |
|---|---:|---:|---:|---:|---:|---:|
| Replayed V1 | 1 | 3.85% | 8 / 0 / 17 | 0 | 0 | 36 |
| Signed temporal differences | 0 | 0% | 5 / 0 / 21 | 5 | 6.67 | 6 |
| Magnitude only | 1 | 3.85% | 4 / 0 / 21 | 6 | 8.01 | 8 |
| Shifted-mask change only | 1 | 3.85% | 4 / 1 / 20 | 1 | 1.33 | 6 |
| Participant change only | 3 | 11.54% | 9 / 1 / 13 | 15 | 20.02 | 11 |
| Participant minus shifted mask | 3 | 11.54% | 6 / 1 / 16 | 7 | 9.34 | 8 |
| **Same model with movement filter** | **3** | **11.54%** | **6 / 1 / 16** | **3** | **4.00** | **8** |
| Stricter earlier-motion filter | 0 | 0% | 0 / 0 / 26 | 0 | 0 | 0 |
| Three models, no filter | 5 | 19.23% | 14 / 0 / 7 | 51 | 68.07 | 37 |
| Three models, movement filter | 4 | 15.38% | 14 / 0 / 8 | 26 | 34.70 | 28 |
| Three models, scene filter | 5 | 19.23% | 14 / 0 / 7 | 0 | 0 | 36 |

The three-model replay merges the V-JEPA interval, CLIP interval and participant-change streams. It was proposed after inspecting the component results. The first frame alone passed the scene filter for 26/26 fight videos and 0/27 controls. A first-frame-only filter preserved the three-model first-warning counts and zero control alarms. It reproduced the earlier two-model filtered replay exactly. This exposes a major shortcut in estimating false alarms. The apparent zero does not establish a low deployment rate. With 44.95 minutes of controls, even zero alarms would give a one-sided 95% Poisson upper limit of about 4.0/hour under a constant-rate assumption.

The movement filter removed four of seven control alarms with no loss of timely first warnings. All remaining control alarms came from `n_379_0_0_1_0` at 8.0, 132.8 and 186.4 seconds. It gained three timely sources and lost the one V1 success. The paired two-sided exact sign test gives p = 0.625. The scene-filtered fusion gained five and lost one, p = 0.21875. These are descriptive after many comparisons on a reused cohort. The movement-model successes occurred in only two folds. A stricter veto went silent. Do not treat silence as evidence of safety.

[All 40 experiment rows](outputs/semantic_20261219/evidence/arms.csv) · [Paired source details](outputs/semantic_20261219/evidence/per_source.csv) · [Frozen replay](outputs/semantic_20261219/checks/results.json) · [Movement controls](outputs/semantic_20261219/motion_check/results.json)

## What ran on real video

The streaming command was exercised on all three successful recordings. It took no boundary, boxes or labels as inputs. Inference on full videos reproduced the pre-contact warning times. The examples are selected demonstrations from the benchmark. The command is for constant-frame-rate video on CPU and does not send operational alarms.

| Source | Fold | First proposal accepted (s) | Contact (s) | Recorded lead (s) | Compute for that decision (ms) |
|---|---:|---:|---:|---:|---:|
| [005](outputs/semantic_20261219/runtime/pos_005_small.json) | 1 | 13.690 | 14.759 | 1.069 | 77 |
| [010](outputs/semantic_20261219/runtime/pos_010_small.json) | 0 | 19.600 | 21.000 | 1.400 | 57 |
| [025](outputs/semantic_20261219/runtime/pos_025_small.json) | 0 | 29.600 | 31.440 | 1.840 | 134 |

Single-run compute includes encoding and scoring after frame delivery. Decode, queueing, model startup, networking and notification delivery are excluded. On 005, even that measured compute would leave about 0.992 seconds. Two of the three successes survive subtracting 100 ms. Delay can move an early error into the nominal interval, so the sensitivity calculation reclassifies every first warning.

## Transfer checks

The standalone participant-change model with the movement filter and V1 were frozen before the external run. Fold 0 was designated primary. Folds 1–4 measure sensitivity on the same recordings. The earlier V-JEPA interval fusion used UT training proxies and was excluded from this transfer comparison.

| Primary fold | UT timely / 20 | Early / late / silent | CAVIAR Walk alarms / 121.8 s |
|---|---:|---:|---:|
| V1 | 0 | 0 / 0 / 20 | 0 |
| Participant change with movement filter | 0 | 9 / 0 / 11 | 1 |

All five folds had zero timely UT results and one CAVIAR alarm for the new model. In fold 0, even allowing a later alert produced zero in-window UT hits. Walk3 triggered at 4 seconds. The [UT and CAVIAR protocol](UT_TRANSFER_20261218.md) uses a kick, punch or push activity-start proxy, separate from physical contact. These are previously examined datasets, outside the fitting set of this student. Transfer failed on this proxy. [Frozen settings](outputs/semantic_20261219/transfer/plan.json) · [External results](outputs/semantic_20261219/transfer/results.json)

Three additional public [Udacity driving videos](https://github.com/udacity/CarND-Advanced-Lane-Lines) produced no proposals in 287 decisions over 114.51 seconds with fold 0. The clips have no verified fight timing labels in this study. They were excluded from recall and false-alarm denominators. [Project](outputs/semantic_20261219/lane_video/project_video.json) · [Challenge](outputs/semantic_20261219/lane_video/challenge_video.json) · [Harder](outputs/semantic_20261219/lane_video/harder_challenge_video.json)

## Reproduce locally

From the repository root in PowerShell, use the existing local CPU interpreter, frozen encoder and saved fold files. The monitor takes a fresh output path. Fold 0 holds out 010 and 025. Fold 1 holds out 005. Never select the fold that works best on a new clip.

```powershell
Set-Location components/c3_aggression_detection
$py = "../../outputs/c3_cpu_runtime/python311/python.exe"
$file = "outputs/first_contact_full_v1/redid/pos_010_small.avi"
$result = "outputs/semantic_20261219/demo_$(Get-Date -Format yyyyMMdd_HHmmss).json"
& $py -B -m src.actor_monitor $file --fold 0 --out $result
(Get-Content -Raw $result | ConvertFrom-Json).warnings
& $py -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```

**32 targeted tests passed.** Coverage includes prefix invariance, gaps and resets, equal mask area, training overlap, first versus later alarms, exposure, the first-frame shortcut, proxy recount, the 010 raw replay and streaming equivalence on all 9,024 cached decisions across 53 recordings. The tests establish reproducibility of these cases.

For a fresh experiment directory with the earlier semantic and V-JEPA caches in place, the generation order is below. Existing experiment directories are intentionally protected. The scripts are local research tools and require the previously downloaded datasets, training caches, CPU libraries and weights. The evidence export also reads the archived raw 010 demo.

```powershell
& $py -B -m src.direction_trial
& $py -B -m src.actor_teacher
& $py -B -m src.actor_student
& $py -B -m src.teacher_replay
& $py -B -m src.motion_check
& $py -B -m src.actor_external
& $py -B -m src.actor_monitor $file --fold 0 --out outputs/semantic_20261219/raw_010.json
& $py -B -m src.actor_evidence
```

## Research decision

Keep the experiment separate from the dashboard and the default checkpoint. A defensible next study should freeze the decision rule, use unseen contact-labelled sources with same-camera benign interactions, and measure the delivered first warning after latency. The most consequential remaining error is premature response. Compare true interactions with earlier approaches in the same camera, with no future participant IDs at inference. Count abstention and silent recordings as misses. No claim of verified threatening intent or reliable 1–3 second advance warning follows from this study.
