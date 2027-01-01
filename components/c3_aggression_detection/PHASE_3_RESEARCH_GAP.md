# Component 03 | Research gap and three candidate contributions

## Question for the supervisor

Can the timing of one person's movement in response to another improve the first warning of physical contact 1–3 seconds ahead, after controlling for movement speed, distance, camera background and processing delay?

Consider two people who approach quickly. In one case they pass each other. In another, one steps away and the other changes course to close the gap again. A system that sees only speed and distance may score both highly. We can test whether the order of those movements helps. Following someone is ambiguous and cannot establish aggressive intent.

## What is already known

[Pre-fight detection](https://homepages.inf.ed.ac.uk/rbf/PAPERS/sbvisapp09.pdf) predates modern deep learning. [Penchala et al.](https://arxiv.org/abs/2609.40014) classify pre-incident clips. [Ganesh](https://arxiv.org/abs/2608.27879) shows how recording cues can distort results. The [VA30 benchmark](https://github.com/nathangamache/violence_anticipation) already compares earlier moments from the same footage and includes an elapsed-time control. Its external imminent classifier scored 0.984 AUROC against separate MEVA footage and 0.481 against calm moments from the same fight videos.

Our [pair forecast](PAIR_PATH_20261225.md) predicted future geometry without improving first warnings. A [timer matched two timely warnings](BOUT_FORECAST_20261223.md). We have already tried [interval survival](src/interval_transfer.py), [causal confirmation](src/approach_forecast.py) and [training with fixed delays](DELIVERY_TRAINING_20261223.md). The [local crop check](REGION_WITNESS_RESULTS.md) gained one timely warning while mean control alarms rose from 1.79 to 3.14 per hour.

**Research gap.** The sources reviewed do not establish whether the relative timing of two people's movements adds useful information for the first delivered 1–3 second warning at a fixed false-alarm budget, once scene, gross motion and clip timing are controlled. This is a testable gap in the evidence reviewed. Priority remains unproven.

## Ranking

Scores are judgments from 1 (low) to 5 (high). Novelty means potential distinctiveness given the closest work found. Feasibility assumes local CPU, existing recordings and no new manual labels. Impact means the value of an answer for this project. Rank favours direct evidence about pre-contact behaviour.

| Rank | Candidate | Novelty | Feasibility | Impact | Main risk |
|---|---|---:|---:|---:|---|
| 1 | Learn whether the order of paired movements adds predictive information | 4 | 3 | 5 | Missing or switched tracks |
| 2 | Train against matched earlier moments and test with false event times | 3 | 5 | 5 | Short recordings lack comparable earlier periods |
| 3 | Learn when a second visual check is worth the CPU delay | 3 | 3 | 4 | Too few cases where the second model changes a decision |

## 1. Test the timing between two people's movements

**Prior work.** [Dyadic Human Motion Prediction](https://arxiv.org/abs/2112.00396) models dependencies between two motion histories. [Nonverbal synchrony and affect](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2014.01323/full) compares real and shuffled interactions. Both ideas exist. The narrower candidate is measuring the additional warning value of the observed timing relative to deliberately misaligned versions of the same pair.

**How to test it.** Use only continuous past tracks. Express each person's movement along and across the line between them. Measure whether a retreat is followed by renewed closing or a turn by a matching turn. Compare this timing with older, equally long blocks of the second person's motion from the same uninterrupted history. Keep real relative positions, speed summaries and visibility fixed. Shift only the response features. Repeat in both directions. A small regularised classifier can use the difference between real and shifted responses.

**Safeguards.** Compare real and shifted histories with equal sample counts and similar motion energy. Avoid wraparound, interpolation across identities and future frames. Camera motion can make everyone appear synchronised. Check background motion and crowd movement. Missing history means unavailable evidence. Use the same fallback for all variants and report coverage. A learner that merely identifies editing artifacts would fail this test.

**Disproof.** Remove the timing features, then replace them with shifted controls. If both alternatives warn just as well on unseen sources, drop the interaction-timing claim. Improvement confined to easily tracked clips is insufficient.

## 2. Learn from comparable moments in the same recording

**Prior work.** [Case-crossover studies](https://www.publichealth.columbia.edu/research/population-health-methods/case-crossover-study-design) compare different times within one case. [Contrast and Mix](https://papers.nips.cc/paper_files/paper/2021/file/c47e93742387750baba2e238558fa12d-Paper.pdf) tackles background bias. VA30 already uses within-video comparisons for evaluation. The possible contribution is training with movement-matched controls and checking first-warning specificity against deliberately misplaced event times.

**How to test it.** In training sources only, match the pre-contact window to earlier non-overlapping periods with similar crowd size, distance, motion and visibility. Use these as lower-priority comparison windows, never verified peaceful behaviour. Train a small ranking model. Compare it with random earlier windows and ordinary negative videos. Keep full-length no-fight recordings for measuring alarm frequency.

**Disproof.** Freeze the warning stream. Compare hits at the actual boundary with hits at plausible earlier placebo boundaries matched for available history. Keep placebo times away from other annotated events. Include an elapsed-time-only predictor. If arbitrary boundaries work equally well, the result does not demonstrate contact-specific timing. Report unmatched recordings to expose selection bias.

## 3. Decide when to spend more time checking an alert

**Prior work.** [AdaFrame](https://arxiv.org/abs/1811.12432) learns the utility of more frames. [EARLIEST](https://web.cs.wpi.edu/~xkong/publications/papers/kdd19.pdf) learns when to stop. [Latency Matters](https://openaccess.thecvf.com/content/CVPR2023/papers/Girase_Latency_Matters_Real-Time_Action_Forecasting_Transformer_CVPR_2023_paper.pdf) evaluates forecasting with computation delay. [BUSTER](https://www.bmva.org/bmvc/2026/proceedings/papers/paper_01051.html) adapts anomaly sampling. Adaptive inference is established.

**How to test it.** Use training-only out-of-fold decisions to learn when a second crop check prevents an error after accounting for measured queue and inference delay. Choose among sending a review request now, waiting for that check or withholding the request. During replay the policy can see current uncertainty, tracking quality and queue state. It cannot see the future result or the true countdown.

**Disproof.** Compare against always checking and never checking on the same CPU. Reject the added complexity if it fails to improve delivered warnings at equal alarm and processing budgets. Include decoding, processing and dashboard arrival in the clock. Historical feature replay alone cannot establish live performance.

## Recommended decision

Use idea 1 as the primary question and idea 2 as its credibility check. First verify how many independent sources contain sufficiently long, stable pair histories and comparable earlier moments. If coverage is poor, prioritise idea 2 using existing visual features. Defer idea 3 until a second check shows repeatable value.

Keep the first warning per recording as the primary endpoint. Count a success only when contact time minus delivery time is between 1 and 3 seconds inclusive. Count premature, late and silent cases separately. Include failed tracking in the denominator. Calibrate on development sources only. Compare to Motion Guard and V1 on identical recordings with the same cooldown. Report observed alarms per hour, exposure hours and uncertainty by recording. Preserve the locked set. Existing repeatedly examined clips support exploratory findings only.

Use anonymous short-lived tracks. Never use facial recognition or infer intent. Retain minimal evidence for human review of every alert. Check errors by lighting, crowding, camera angle and visibility. Keep AI timestamps provisional and exclude them from verified-contact claims.

## Search scope and limits

Targeted searches covered pre-fight detection, dyadic motion prediction, lagged responses, surrogate synchrony, matched temporal controls, background bias, adaptive halting and latency-aware forecasting. Sources include research articles, preprints and a technical repository. This was a targeted prior-work search using abstracts and selected text. It does not establish worldwide novelty. No model was trained or promoted in this phase.
