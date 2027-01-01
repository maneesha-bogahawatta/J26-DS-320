# Component 03 system status

13 December 2026. The recorded-video research system runs locally. The scientific goal of reliable 1-3-second pre-contact aggression warning is **not complete**.

The latest contact-supervised RGB experiment was rejected after full-recording and matched dancing-control tests. The hard-negative version found three 1–3-second contact-window hits among six fights, but its **first warning was timely in zero of six**; repeated warnings created the apparent hits. The initial RGB head also fired 19 times in four publisher dancing controls (6.09 minutes). Publisher person-box annotations included both future fight participants in the target interval in only 9 of 27 eligible recordings; that is a retrospective annotation-coverage audit, not an inference feature. See [REDID_CONTACT_RGB_PILOT.md](REDID_CONTACT_RGB_PILOT.md). The dashboard default, alerts policy and teammate components were not changed.

## Working end-to-end path

`RUN_C3_DASHBOARD.ps1` and `RUN_C3_DEMO.ps1` now select the first working Python from the original `.venv` or the local CPU runtime. The original `.venv` executable currently points to a removed Python installation. The launchers also use the already installed local FFmpeg executable when it is absent from PATH. Existing models and dashboard files are unchanged.

`src.predict_advanced.render` now preserves an authentic MP4V annotated output if FFmpeg is unavailable and records its browser compatibility status. With the local FFmpeg available, it produces H.264. The fallback avoids losing the analysis result on a machine without FFmpeg; browser playback still requires a browser-supported codec.

On the existing F_147 eight-second clip, the demo produced 40 decisions, 37 usable model decisions, two research incident candidates, `scores.csv`, `prediction.json` and an annotated `demo.mp4`. The H.264 stream decoded all 240 frames over eight seconds. The integrated dashboard started at a temporary port and `/api/v1/c3/bootstrap` returned HTTP 200. The demo-server and dashboard-adapter tests passed: 22 tests and 23 subtests. `git diff --check` passed. No operational notification was emitted or enabled.

## Run locally

```powershell
Set-Location 'C:\Users\Kulanjana\Downloads\J26-DS-320'
.\components\c3_aggression_detection\RUN_C3_DASHBOARD.ps1 -Port 8000
# Open http://127.0.0.1:8000/ in a browser.
```

If port 8000 is already occupied, stop that process or use another unused port such as 8013. For a standalone recorded-video check:

```powershell
Set-Location 'C:\Users\Kulanjana\Downloads\J26-DS-320\components\c3_aggression_detection'
.\RUN_C3_DEMO.ps1 -Video 'outputs\pp1_v1\upload_source\F_147_pp1_review.mp4' -Seconds 8
```

## Remaining research gap

The current ST-GCN, recovered-pose interaction model and exploratory source-relative RGB probes all missed the five available full-recording first-contact events at the 1-3-second horizon. An RGB probe had high coverage but selected a no-warning development threshold. These are negative research results, not a verified early-warning system. The supplied `CCTV_Violence_Anticipation.docx` review also finds no single documented benchmark combining explicit cue onset, verified first contact, continuous normal footage and source separation. PETS2014 ARENA is a promising multi-camera/attack lead, but current media and annotation access and first-contact timing remain unverified. The next evidence-producing step is acquisition and audit of such a dataset followed by frozen source-separated evaluation. The present working prototype should remain labelled as research scores requiring operator review.
