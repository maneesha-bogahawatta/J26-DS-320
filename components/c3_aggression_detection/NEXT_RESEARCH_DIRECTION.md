# New research direction: within-scene escalation, not clip identity

12 December 2026. This is a **proposal and access assessment**, not a measured improvement.

## Evidence changing the direction

The current recovered-pose interaction model missed all five previously used full-recording first-contact events at the 1–3-second horizon. It provided scores on only 17.63% of benign decisions. Another pose-only head is unlikely to help when the pair is not visible. See [the completed CPU comparison](INTERACTION_RETRAIN_RESULTS.md).

The [VA30 violence anticipation study](https://github.com/nathangamache/violence_anticipation) reports that SigLIP 2 prompt scores can separate violent from clean *videos*, yet on external CCTV fights its pre-fight seconds did not score higher than calm seconds **within the same fight video** (AUROC 0.40 early, 0.48 imminent). The authors explicitly report that setting and source cues may dominate. Its published onset corrections were AI reviewed, not independently human verified; many onsets remained unresolved. This is a direct warning against presenting video-level AUROC as evidence of a visible 1–3-second buildup. The [VA30 data statement](https://github.com/nathangamache/violence_anticipation/blob/master/DATA.md) says onset tables and folds are public, while video and extracted features are not redistributed.

[CCTV-Fights](https://www.ntu.edu.sg/docs/librariesprovider106/publications/9-action-recognition/detection-of-real-world-fights-in-surveillance-videos.pdf) has frame-level fight *segments*, including 280 CCTV videos. Its published boundary includes a few seconds extra around the event, so it cannot automatically serve as first physical-contact truth. [UBI-Fights](https://socia-lab.di.ubi.pt/EventDetection/) supplies frame-level fight/normal labels but likewise does not define threatening cues. [Holmes-VAU/HIVAU-70k](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhang_Holmes-VAU_Towards_Long-term_Video_Anomaly_Understanding_at_Any_Granularity_CVPR_2025_paper.pdf) adds multi-granularity anomaly descriptions and temporal supervision, but its labels are broader than pre-contact aggression. These datasets are useful for auxiliary representation learning and controls, with label meaning preserved.

## Testable contribution

**Hypothesis:** A source-relative escalation signal from the same camera will distinguish an approaching physical fight from ordinary activity better than an absolute violence score. Build a causal running baseline using only past frames of that camera. Measure change in RGB motion/appearance, pair proximity and optional audio (when present), and explicitly flag missing pose. A learned gate can downweight pose when people are occluded. Compare it with frozen RGB, ST-GCN and the current interaction head. A source-relative signal is a proposed contribution, not proven novelty or accuracy.

The decisive evaluation is **within-video**: compare each 1–3-second pre-contact interval with earlier calm intervals from the *same recording*. Also compare against a position-only baseline that knows video age but not content. Report 1, 2 and 3-second event recall, false alarms/hour on whole no-fight videos, score coverage, and source-level bootstrap intervals. A threshold must be selected on source-separated development data. Keep the locked test untouched. This blocks the shortcut of recognizing the kind of clip rather than a visible buildup.

## Data path

1. Obtain original XD-Violence and/or UCF-Crime videos named in VA30's public catalog, then align their published onset timestamps and exclude unresolved onsets. Preserve the AI-reviewed provenance. Verify source licensing and duplicates before fitting.
2. Use VA30's public folds as an independent anticipation benchmark at its stated 10–30-second horizons first. Re-define a **separate** 1–3-second contact endpoint only for sources whose timestamp truly marks physical contact; fight segment start is insufficient.
3. Use HIVAU temporal descriptions only as auxiliary cues or soft supervision. Do not convert anomaly captions into verified pre-contact aggression labels.
4. Extend to audio where source audio exists, and report visual-only/audio-only/fusion ablations. A CCTV camera without a microphone remains visual-only.

The immediate engineering task is to implement a source-relative RGB baseline and within-video evaluation on accessible footage. It can be run locally on CPU using precomputed frozen features. It must be compared with a video-age baseline before interpreting any gain. No claim of a working 1–3-second predictor is supported yet; data access and first-contact label provenance are the main gating issues.

## First within-scene screen completed

`src/within_scene_screen.py` reads frozen interaction score timelines and compares the maximum score 1–3 seconds before contact with the maximum more than six seconds before contact in each same recording. It does not fit a new model. Of five existing fights, only two had usable scores in **both** intervals. Their near-minus-far maximum changes were -0.0094 and -0.0241. The other three lacked a score in the target interval or adequate history. This small screen rejects the idea that the **current pose-only interaction score** already rises reliably before contact. It strengthens the case for a visual fallback and a genuinely new within-scene model; it is not an evaluation of that proposed model.

## CPU visual experiment completed

`src/scene_relative_rgb.py` reused the existing frozen V-JEPA 2.1 RGB embeddings and original source-separated UBI fitting/development contexts. Each score input is the difference between the current embedding and a causal running mean of up to 15 seconds from the same scene; no future embeddings or person tracks are used. Three regularization settings were tried, then a within-scene ranking objective was explored in a second run. Both experiments used 242 positive and 328 negative usable **weak/proxy** fitting decisions. Neither produced a development 1–3-second hit under the existing false-positive and off-window budgets. The selected threshold in both was 1.000001, which disables warnings. On the previously used full-recording diagnostics, both yielded 0/4 main timely hits, 0/1 short-history hit and zero benign alarms over 0.52 hour. RGB coverage was high (for example, 2,103/2,124 decisions in the expanded cohort), so the failure is no longer explained only by missing pair poses. These diagnostics were previously examined and the second ranking run is exploratory, not independent confirmation.

This result rules out a simple causal RGB difference as a demonstrated solution. The next research step must change supervision or use a dataset with explicit pre-incident cues; relabelling fight onset as cue onset would not resolve the research question. VA30 provides a useful new benchmark definition and public onset tables, but its video files require separate acquisition and its AI-reviewed onset labels do not verify aggressive cues.

## New dataset lead: PETS2014 ARENA

The [Instantaneous Threat Detection paper](https://publications.tno.nl/publication/34610211/jZ4Oor/burghouts-2014-instantaneous.pdf) describes 23 ARENA parking-area videos, including three scenarios of aggression toward a truck driver, other threat scenarios and 11 normal scenes. It reports track-level threat/normal labels and per-second activity labels including fight, approach and loitering. The [PETS2014 dataset paper](https://centaur.reading.ac.uk/47390/1/avss_datasetdesc_pets2014_centaur.pdf) describes four 30-fps visual cameras, multiple actors, innocent abnormalities, and complex attack-to-person events. This is relevant to both pre-contact cues and the proposed multi-camera extension. The scenario is acted and small; vehicle theft and loitering are outside the current physical-fight target, so labels must be filtered by behavior and not pooled blindly.

The paper points to PETS2014 for downloads. Historical [FTP statistics](https://www.ftpstatus.com/reports/ftp.cs.rdg.ac.uk.pdf) list archives, but the original PETS2014 website and FTP endpoint were not reachable in this review. No ARENA media or annotation file has been downloaded, so its exact pre-contact timestamp definitions and current availability are **unverified**. The 2014 paper's attack event starts may still cover contact rather than a 1–3-second precursor. An ingestion experiment should begin only after both the media and annotation schema are obtained. Do not claim that this dataset already solves the task.

Two causal-processing tests passed. Reproduce the visual runs with separate new output directories:

```powershell
& $python -B -m src.scene_relative_rgb --out "outputs/scene_relative_rgb_$(Get-Date -Format yyyyMMdd_HHmmss)"
```

```powershell
Set-Location 'C:\Users\Kulanjana\Downloads\J26-DS-320\components\c3_aggression_detection'
$python = (Resolve-Path '..\..\outputs\c3_cpu_runtime\python311\python.exe').Path
& $python -B -m src.within_scene_screen
```
