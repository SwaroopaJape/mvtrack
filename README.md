# mvtrack: multi-camera pedestrian detection and tracking that survives camera failures

**CS435 Deep Learning project, IIT Goa** · Swaroopa Jape, Sahil

Seven cameras film the same public square ([Wildtrack](https://www.epfl.ch/labs/cvlab/data/data-wildtrack/)).
One camera misses people hidden behind others, but together the cameras see almost everyone. mvtrack:

1. **detects** people on the ground plane by fusing all seven views (MVDet),
2. **stays robust when cameras are missing** by training with randomly dropped views (DropView), and
3. **tracks** each person over time with a Kalman filter that knows which cameras are still working
   (our *visibility-aware* tracker).

![Plain vs visibility-aware tracking while cameras fail](report/figs/demo_failure.gif)

*Three cameras fail during the test sequence. Top: plain tracker. Bottom: visibility-aware tracker.
Red rings mark identity switches (39 vs 28 in this example; the median reduction over 10 runs is 3.5).*

## Pipeline

```mermaid
flowchart LR
  A["7 camera images"] --> B["ResNet-18 features<br/>(shared weights)"]
  B --> C["warp each view onto a<br/>120 × 360 ground grid (10 cm)"]
  C --> D["concatenate + conv head<br/>→ occupancy heatmap"]
  D --> E["peaks > 0.4, NMS 50 cm<br/>→ ground positions"]
  E --> F["Kalman filter + Hungarian matching<br/>→ one ID per person"]
  G["which cameras are alive"] -.-> F
```

- **Detector (MVDet).** Each view goes through a shared ResNet-18. Its feature map is projected onto the ground
  with the camera's calibration (a homography), the seven projected maps are stacked, and a small
  convolutional head predicts how likely a person is to stand in each 10 cm cell.
- **Training variants.** We train four models in a 2 × 2 design: with or without *augmentation*
  (colour jitter, crops with the homography updated to match, ground-plane flips) and with or without
  *DropView* (each camera is hidden with probability 0.25 during training).
- **Tracker.** Constant-velocity Kalman filter on the ground plane in metres, Hungarian matching with a 1.5 m gate.
- **Visibility-aware tracker.** For each ground cell, `f = cameras that normally see it / cameras still working
  that see it`. Where `f > 1`, detections are trusted less (measurement noise × `f^α`) and tracks are kept alive
  for longer before deletion. With every camera working `f = 1`, so it behaves exactly like the plain tracker.
- **Baseline (late fusion).** YOLO detects people in each camera separately; the bottom of each box is projected
  to the ground and nearby points are merged.

## Results

Wildtrack test split (last 40 annotated frames). MODA/MODP/precision/recall at a 0.5 m match radius,
tracking at 1 m.

**All 7 cameras working**

| Method | MODA | MODP | Precision | Recall | IDF1 | MOTA | ID switches |
|---|---|---|---|---|---|---|---|
| Late fusion (YOLO per view) | 61.8 | 62.3 | 80.4 | 81.7 | 71.3 | 59.1 | 38 |
| Run A: MVDet | 84.0 | 72.8 | 92.2 | 91.8 | 84.1 | 80.2 | 25 |
| Run B: + aug + DropView | 83.2 | 74.3 | 95.7 | 87.1 | 85.8 | 80.3 | **7** |
| Run C: + DropView | 84.5 | **75.2** | 92.8 | 91.6 | 87.2 | 83.2 | 13 |
| Run D: + aug | **86.8** | 74.4 | 92.1 | **95.0** | **88.0** | **85.4** | 21 |

**Cameras removed** (MODA, mean over camera subsets of each size)

| Method | 7 cams | 5 cams | 3 cams | 1 cam |
|---|---|---|---|---|
| Late fusion | 61.8 | 53.5 | 44.1 | **19.3** |
| Run A: MVDet | 84.0 | 56.3 | 19.8 | 0.9 |
| Run B: + aug + DropView | 83.2 | 74.1 | 53.4 | 9.7 |
| Run C: + DropView | 84.5 | **75.7** | **55.7** | 13.6 |
| Run D: + aug | **86.8** | 62.5 | 26.7 | 0.4 |

![MODA and IDF1 vs number of cameras](report/figs/robustness.png)

**Cameras failing during tracking** (3 cameras go offline one by one; IDF1, mean over 10 random failure schedules)

| Detector | Plain tracker | Visibility-aware | Gain | p (paired t-test) |
|---|---|---|---|---|
| Late fusion | 63.5 | 65.9 | **+2.5** | 0.016 |
| Run A | 64.3 | 66.2 | **+1.9** | 0.036 |
| Run B | 76.2 | 76.7 | +0.5 | 0.37 |
| Run C | 78.9 | 80.0 | +1.1 | 0.096 |
| Run D | 70.4 | 71.3 | +0.9 | 0.059 |

**Takeaways**

- Fusing views on the ground plane beats per-view detection by 21 to 25 MODA.
- DropView is what makes the detector robust: with 3 cameras, 55.7 MODA (run C) vs 19.8 (run A).
  Augmentation alone helps with all cameras but not when cameras are missing.
- The visibility-aware tracker changes nothing when all cameras work and helps most for detectors
  that were not trained for missing cameras.
- Limits: 40 test frames and one scene; with a single camera, late fusion beats MVDet; the tracker gains
  do not survive a correction for testing 5 detectors.

## Demo

[`demo.ipynb`](demo.ipynb) walks through the whole system on real test frames: the seven views and the
calibration, what each camera contributes on the ground, the fused heatmap vs the ground truth, the YOLO
baseline, DropView with three cameras, tracking, and a live camera-failure run comparing the two trackers.
It needs the dataset and the trained checkpoints (see below) and runs in a few minutes on a GPU.

## Setup

Requires Linux, an NVIDIA GPU with 8 GB, and [uv](https://docs.astral.sh/uv/) (Python 3.13).

```bash
uv sync        # installs PyTorch (CUDA 12.8 build), kornia, motmetrics, ultralytics, ...
```

Download Wildtrack from the [EPFL CVLab page](https://www.epfl.ch/labs/cvlab/data/data-wildtrack/) and place it at
`data/Wildtrack/` (with `Image_subsets/`, `annotations_positions/` and `calibrations/` inside).

## Usage

```bash
# Train (about 50 min per run on an RTX 5050 Laptop GPU)
uv run python train.py --run run_a                    # plain MVDet
uv run python train.py --run run_b --aug --dropview
uv run python train.py --run run_c --dropview
uv run python train.py --run run_d --aug

# Detect on the test frames for every camera subset (127 subsets)
uv run python infer.py --run run_a

# Late-fusion baseline (YOLO on CPU, boxes are cached)
uv run python baseline.py --tune                       # tune on train frames
uv run python baseline.py                              # score the test frames

# Track
uv run python tracker.py --dets outputs/detections/run_a/C1234567/test.txt
uv run python tracker.py --dets outputs/detections/late_fusion/C135/test.txt --vis-aware --cams 1,3,5

# Rebuild every table and figure from the saved detections
uv run jupyter nbconvert --to notebook --execute --inplace analysis.ipynb
```

`train.py --memtest` and `--smoke` are quick checks before a full run. All tuning (YOLO threshold and merge
radius, tracker gate and lifetimes, α / k / cap of the visibility-aware tracker) uses training frames only;
the tuned values are in `outputs/results/*.json`, and the test split is scored once.

## Repository layout

```
train.py          MVDet training (--aug, --dropview, --resume)
infer.py          detection on every camera subset, camera-failure schedules
baseline.py       late-fusion baseline (YOLO per view -> ground points -> merge)
tracker.py        Kalman + Hungarian tracker, visibility-aware mode, evaluation, experiments
geometry.py       ground <-> image conversions (wraps MVDet's calibration code)
render.py         plotting helpers and the failure GIF
demo.ipynb        end-to-end demo on real test frames
analysis.ipynb    builds every table and figure from saved detections
mvdet/            vendored MVDet code (with our fixes, see below)
outputs/results/  result tables, tuned parameters, training logs
report/figs/      figures
NOTES.md          geometry and method notes
```

## Implementation notes

- **NaN fix.** One ground cell lies on camera C3's horizon, where the original perspective warp divides by
  almost zero and produced NaN on every step. The warp is now a `grid_sample` on sampling grids precomputed once
  per camera, with horizon and behind-camera cells masked to zero.
- **Training setup.** bf16 mixed precision, frozen ResNet stem and first block, SGD with a one-cycle schedule
  (max lr 0.1), 10 epochs, batch size 1. Peak memory about 6.6 GB.
- **Evaluation.** MVDet's Python MODA code, changed so frames with no detections count as misses
  (the original skipped them). This is one reason our run A (84.0) is below the MVDet paper (88.2).

## Credits

- T. Chavdarova et al., *WILDTRACK: A Multi-camera HD Dataset for Dense Unscripted Pedestrian Detection*, CVPR 2018.
- Y. Hou, L. Zheng, S. Gould, *Multiview Detection with Feature Perspective Transformation* (MVDet), ECCV 2020.
  Code vendored in `mvdet/` from [hou-yz/MVDet](https://github.com/hou-yz/MVDet).
- J. Vora et al., *Bringing Generalization to Deep Multi-View Pedestrian Detection* (GMVD, source of DropView),
  WACV Workshops 2023.
- M. Engilberge et al., *Two-level Data Augmentation for Calibrated Multi-view Detection* (MVAug), WACV 2023.
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) for the late-fusion baseline (AGPL-3.0).
