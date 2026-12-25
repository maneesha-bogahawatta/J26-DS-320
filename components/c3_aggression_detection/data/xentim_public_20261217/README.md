---
license: other
license_name: xentim-sample-evaluation
license_link: https://xentim.com/datasets/violence-detection/licence.txt
pretty_name: Violence Detection Dataset Sample
task_categories:
- video-classification
tags:
- violence-detection
- fight-detection
- keypoints
- skeleton
- action-recognition
- synthetic
- cctv
- computer-vision
size_categories:
- n<1K
extra_gated_heading: Get the free Violence Detection Dataset sample
extra_gated_prompt: This sample is for internal evaluation only. See LICENSE.txt. Your details go to Xentim (TATO STUDIO sp. z o.o.), so we can reply about your evaluation. Privacy policy https://xentim.com/en/privacy-policy
extra_gated_button_content: Get the sample
extra_gated_fields:
  Company or institution: text
  Work email: text
  Role: text
  What will you test it on?: text
  I agree to use this sample for internal evaluation only: checkbox
---

# Violence Detection Dataset v1.1: free sample

Free evaluation sample of a synthetic dataset for skeleton-based fight and violence detection in CCTV.

[![Violence Detection Dataset: one labelled event from the sample, played back as skeleton data](https://huggingface.co/spaces/xentim/README/resolve/main/assets/fights/cover.gif)](https://xentim.com/datasets/violence-detection/)

**Synthetic data:** no real people and no personal data.

## See the data

![A grid of events from the free sample, played back as skeleton data with their labels](https://huggingface.co/spaces/xentim/README/resolve/main/assets/fights/grid.gif)

Six fight classes next to six look-alikes: a hug, a handshake, a high five, a dance, a playful push and a pat on the back. The look-alikes are there so a model learns the difference.

## Every frame is labelled

![One labelled frame: skeleton, bounding box and the values stored for it](https://huggingface.co/spaces/xentim/README/resolve/main/assets/fights/labels.png)

Each row of `data/frames.parquet` is one person in one frame from one camera: keypoints with visibility, a bounding box, a track id, the role in the event, the action and the phase of the fight. `data/index.csv` adds fight start, first contact and fight end for every sequence.

## One event, twelve cameras

![The same moment of one event seen from twelve cameras](https://huggingface.co/spaces/xentim/README/resolve/main/assets/fights/cameras.png)

Every simulated event is filmed from 3 fixed CCTV positions and 9 varied viewpoints, each with its own height and lens.

## What is in this sample

- 288 sequences from 24 simulated events
- `data/frames.parquet`: one row per frame and camera
- `data/index.csv`: one row per sequence
- `data/skeleton3d/`: 3D skeletons
- `preview_videos/`: short skeleton previews
- `00_OVERVIEW_*.mp4`: overview of the sample
- `DATASHEET.md`: full specification and known limits

This is skeleton data, with no RGB video.

## Load it

```python
import pandas as pd

index = pd.read_csv("data/index.csv")
frames = pd.read_parquet("data/frames.parquet")
print(index.head())
```

## Full dataset

[![The free sample compared with the full dataset](https://huggingface.co/spaces/xentim/README/resolve/main/assets/fights/full.png)](https://xentim.com/datasets/violence-detection/)

12,396 sequences, 3.17 million labelled frames, 2 to 6 people per event, 12 virtual cameras per event, multi-person keypoints, roles, actions, phases and contact events, 10 fight classes and 10 hard negative classes.

Commercial licence, from 3,000 EUR: [Violence Detection Dataset](https://xentim.com/datasets/violence-detection/)

All Xentim datasets (falls, violence, railway track intrusion, fire and smoke, care room): [xentim.com/datasets](https://xentim.com/datasets/)

## Licence

Free for internal evaluation only, see [LICENSE.txt](LICENSE.txt). Using it in a product needs a paid licence.

Questions or custom data: contact@xentim.com
