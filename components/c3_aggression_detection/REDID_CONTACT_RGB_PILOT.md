# Re-DID contact-supervised RGB pilot

**Correction** See [the split audit and corrected run](FIRST_ALARM_RESEARCH.md). The historical runs below reused UBI validation controls for fitting and development. The current script uses training controls and first-alarm selection, so reruns differ from these archived results.

13 December 2026 · local CPU · exploratory Component 03 experiment

## Decision

**Do not promote this candidate.** A contact-supervised RGB head found some 1–3-second windows on previously inspected full fight recordings, but it produced many warnings elsewhere in those same recordings. A past-only change gate increased both hits and nuisance warnings. Neither result establishes reliable early aggression prediction. The existing dashboard and default ST-GCN checkpoint are unchanged.

A subsequent frozen replay on four publisher dancing videos provided a stronger matched control: **19 RGB alerts and 58 change-gate alerts in 6.09 minutes**. These were the first four lexicographic dancing sources, selected without looking at scores; all four elicited RGB alerts (3, 9, 3, 4). Their activity labels are publisher dancing controls, not exhaustive frame-by-frame contact reviews. Their short total duration limits any population alarm-rate estimate, but the result decisively rejects promoting this head for the current system.

An exploratory retraining used the first two dancing recordings as separate hard-negative fitting sources, reserving the other two dancing recordings from fitting and threshold selection. Those two controls had already been inspected in the earlier four-video diagnostic, so they are not an independent final test. The retrained head produced zero alerts on those two controls and 3/6 **any-warning** contact-window hits in the previously inspected full fights. However, its **first warning was timely in 0/6 fights**: four first warnings came more than three seconds before contact and two came within one second of or after contact. It still produced 52 off-window fight warnings, including 33 earlier than three seconds before contact. Therefore its apparent 3/6 hit count comes from repeated alerts, not a useful first warning. This head was also rejected. Its development-selected threshold was 0.55; 70 positive and 820 negative usable fitting decisions included the dancing hard negatives. Results are in `outputs/redid_rgb_contact_dance_v2/results.json`.

The shared response-forecast evaluator now also reports `first_warning_detected`, `first_warning_recall`, and `premature_first_warnings` alongside its existing any-warning metric. Future response-forecast threshold selection and research-target gates use first-warning recall and its paired source bootstrap; repeated later warnings cannot satisfy the target. This changes future evaluation/selection rules without altering trained weights, the default dashboard policy, or old result files. A regression test confirms that a premature first warning followed by a later target-window warning does not count as a timely first warning.

| Frozen policy | Full fight recordings warned 1–3 s before published contact | Warnings elsewhere in those six fight recordings | Alerts on six complete weak no-fight recordings (20 min) |
|---|---:|---:|---:|
| Current ST-GCN | 0/6 | 3 | 28 |
| Contact-supervised RGB head | 2/6 | 52 | 0 |
| RGB head + causal within-scene change | 3/6 | 78 | 66 |

Of the RGB head's 52 off-window fight warnings, 32 occurred more than three seconds before published contact; 20 occurred within one second before contact or afterward. The change gate's 78 comprise 46 earlier-than-three-second and 32 late/after-contact warnings. These off-window warnings include continuing fight activity, so they are not all equivalent to false alarms on normal footage. They do show that the head is poorly localized to the requested warning horizon. The six normal recordings supply only 0.333 hour of exposure; their alarm rates have high uncertainty.

## Training and evaluation boundary

The publisher's Re-DID action interval starts at first contact, so it supplies a contact endpoint, **not an independently verified pre-contact threatening cue** ([Re-DID publisher page](https://loki.disi.unitn.it/~ReDID/)). This experiment used the existing causal V-JEPA 2.1 RGB embeddings. Six full fights and six full weak no-fight recordings were reserved from fitting and threshold selection by source group. The remaining cropped contexts supplied 16 fight and 16 control fitting sources (70 positive and 361 negative usable decisions). Development used four fight and six control sources. The contact targets are 1.1–2.9 seconds before published contact; 3.1–6.5 seconds before contact are negatives; boundary and post-contact decisions are excluded. No claim is made that these targets identify observed cues.

One fixed linear readout was trained with a within-source ranking term. The alert threshold 0.50 was selected only on development sources under the current model's development control-alert and off-window budgets. It hit 2/4 development contact scenes with zero control alerts. The separate causal change gate uses the current score minus the median of scores 1.2–4.0 seconds earlier in the same scene, requiring at least two earlier observations. Its threshold 0.06 was likewise selected on development, where it hit 3/4 with two control alerts. It never uses future observations or crosses segment IDs.

The full recordings were already inspected in earlier Component 03 diagnostics. This is **not an independent final test**, even though the sources were excluded from this pilot's fitting and threshold selection. An earlier crop-position control showed why event-centered short clips can produce misleading contact-window success; the full-replay comparison here is the relevant screen. The locked UBI test set was not accessed.

The publisher's separate `dancing/vids/` directory supplied the four dancing controls. The official annotation archives were hash recorded; the downloaded fight-video ZIP was discarded after its 30 files matched the fight videos already present by SHA-256. Dancing videos and their RGB score receipts are in `data/redid_dancing_controls_v1/` and `outputs/redid_dancing_screen_v1/`. The raw RGB head did not fit or tune on dancing clips.

The publisher person-box audit joined fight participant IDs from `actions_bboxes.zip` with `person_bboxes.zip`, using the future IDs **only for retrospective analysis**. Among 27 fight recordings with at least one frame in the 1–3-second target interval, both fight participants had publisher boxes in that interval in 9; across all 30, both were annotated in 341/1,547 eligible frames. The separate interpersonal-space boxes appeared in the target interval in 13/30 sources. Missing annotations do not prove a person was visually absent, and these oracle IDs cannot be used by an online predictor. They show why a system requiring two observed person tracks needs a measured coverage gate. Details are in `outputs/redid_pair_annotation_audit_v1/results.json`.

## New dataset access check

[URBANITE](https://github.com/Vicomtech/Urbanite) is an interesting synthetic multi-camera source: its documentation describes `Hit_step1` as the moment the victim receives an attack, per-camera joint visibility, stable cross-camera person IDs, and fight scenarios that begin with normal behavior. Its noncommercial terms prohibit generative-model training, which is separate from this discriminative task. I inspected the official repository at commit `e792b271193990ec37c0b773ccd506fc966687e8`. The repository contains helper scripts and documentation, but no media or VCD annotation sample, and [there is no GitHub release](https://github.com/Vicomtech/Urbanite/releases). No actual URBANITE experiment or data import was possible. A temporary helper checkout was removed after this audit. Synthetic performance would still need separate real CCTV validation.

## Reproduce

From this component directory in PowerShell, use a fresh output path:

```powershell
& ..\..\outputs\c3_cpu_runtime\python311\python.exe -B -m src.redid_rgb_contact_pilot --out outputs/redid_rgb_contact_new
& ..\..\outputs\c3_cpu_runtime\python311\python.exe -B -m src.redid_rgb_contact_pilot --dance-hard-negative --out outputs/redid_rgb_contact_dance_new
& ..\..\outputs\c3_cpu_runtime\python311\python.exe -B -m src.redid_dancing_screen --out outputs/redid_dancing_screen_new
& ..\..\outputs\c3_cpu_runtime\python311\python.exe -B -m src.audit_redid_pair_annotations
```

The measured results and source-level warnings are in `outputs/redid_rgb_contact_pilot_v2/results.json`; the experimental checkpoint is `outputs/redid_rgb_contact_pilot_v2/experimental_head.pt`. Neither is installed as the dashboard default. The dancing and pair-coverage receipts are in their respective output directories. Twenty-seven relevant tests passed. `git diff --check` passed with only existing line-ending notices.

## Next research gate

The next model should be trained and selected on complete source recordings or chunks chosen independently of contact time, with a constraint on warnings both in normal videos and far outside the 1–3-second interval in fight videos. More source-diverse pre-contact cues and complete normal hours are needed. Reusing these six fights again cannot provide an independent success claim.
