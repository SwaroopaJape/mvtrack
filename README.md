# mvtrack: multi-camera pedestrian detection and tracking that survives camera failures

**CS435 Deep Learning project, IIT Goa** · Swaroopa Jape, Sahil

In a crowded scene, any single camera loses people behind others. With several overlapping cameras, someone
hidden in one view is usually visible in another. The catch is that real camera networks are not reliable:
cameras freeze, disconnect or get blocked.

**mvtrack** turns seven overlapping views of a busy square ([Wildtrack](https://www.epfl.ch/labs/cvlab/data/data-wildtrack/))
into a single bird's-eye map, detects every pedestrian on it, and tracks each one over time with a stable ID.
It is built to keep working when cameras drop out.

![Plain vs visibility-aware tracking while cameras fail](report/figs/demo_failure.gif)

*Three cameras fail during the test sequence (grey squares). Top: plain tracker. Bottom: our visibility-aware
tracker. Each colour is one track ID; red rings mark identity switches (39 vs 28 in this example; the median
reduction over 10 random failure schedules is 3.5).*

## What we did

1. **Detection by fusing views on the ground plane (MVDet).** Image features from all seven cameras are
   projected onto a shared bird's-eye-view (BEV) grid, so a person blocked in one view is still found from the
   others. This beats detecting people in each camera separately by **21–25 MODA**.
2. **Robustness to missing cameras (DropView).** Hiding random cameras during training keeps the detector usable
   when cameras go offline: with 3 of 7 cameras, **55.7 MODA instead of 19.8**.
3. **A visibility-aware tracker.** A Kalman-filter tracker that knows which cameras are still working, trusts
   detections less where coverage dropped and keeps tracks alive longer there. Under random camera failures
   it raises IDF1 for every detector we tested (up to **+2.45**) and cuts ID switches, while it is exactly the
   plain tracker when all cameras work.

## How it works

```mermaid
flowchart LR
  A["7 camera images<br/>(720 × 1280)"] --> B["ResNet-18 features<br/>(shared weights)"]
  B --> C["project each view onto a<br/>120 × 360 ground grid (10 cm)"]
  C --> D["stack views + conv head<br/>→ occupancy heatmap"]
  D --> E["peaks > 0.4, NMS 50 cm<br/>→ ground positions"]
  E --> F["Kalman filter + Hungarian matching<br/>→ one ID per person"]
  G["which cameras are alive"] -.-> F
```

### 1. Detection (MVDet)

- Each view goes through a shared ResNet-18 (its last two blocks dilated instead of strided, so the feature map
  keeps more spatial detail).
- Each camera's feature map is projected onto the ground with its calibration (a homography). The ground area is
  12 m × 36 m, split into a 120 × 360 grid of 10 cm cells.
- The seven projected maps (7 × 512 channels) and two coordinate channels are stacked. A small convolutional
  head turns them into an occupancy heatmap: how likely a person is to stand in each cell.
- Cells above 0.4 are candidates; non-maximum suppression with a 50 cm radius keeps one point per person.
- Training loss: Gaussian-smoothed MSE on the BEV heatmap plus a per-view loss on head and foot positions.

### 2. Training for missing cameras

We train four models in a 2 × 2 design:

| Run | Augmentation | DropView | What it tests |
|---|---|---|---|
| A | – | – | plain MVDet |
| B | ✓ | ✓ | both |
| C | – | ✓ | DropView alone |
| D | ✓ | – | augmentation alone |

- **DropView:** each camera is hidden with probability 0.25 per training sample (at least one camera is always kept).
  A hidden camera contributes zero features, but the target still contains every person, so the model learns to
  find people from the cameras that remain.
- **Augmentation:** colour jitter and blur, a random crop per view with the homography updated to match, and a
  random flip of the ground plane along its long axis.

### 3. Tracking

- The tracker works on the detected ground positions in metres. Each person is one track with a
  constant-velocity Kalman filter (state: position and velocity, one step = 0.5 s).
- Every frame, predicted track positions are matched to new detections with the Hungarian algorithm, within a
  1.5 m gate. A matched detection keeps the track's ID; an unmatched one starts a new track with a new ID.
- A new track is confirmed after 2 hits. A confirmed track that is missed coasts on its prediction for up to 3
  frames before it is deleted, so a briefly hidden person comes back with the same ID.

### 4. Visibility-aware tracking

For each ground cell we precompute how many cameras see it. When cameras fail, we compute a coverage factor
`f = (cameras that normally see the cell) / (working cameras that still see it)`. Where `f > 1`:

- detections are trusted less: the measurement noise becomes `R · f^α`;
- tracks are kept alive longer: the miss budget grows to `max_misses + round(k · (f − 1))`, capped.

With all cameras working `f = 1` everywhere, so the tracker gives exactly the same output as the plain one.
α = 3, k = 2 and the cap of 5 misses were tuned on training frames with simulated failures.

### 5. Baseline: late fusion

YOLO (`yolo26m`, COCO person class) runs on each camera separately. The bottom-centre of each box is projected to
the ground, and points within 75 cm of each other are merged. The confidence threshold (0.8) and merge radius were
tuned on training frames.

## Experimental setup

- **Data:** Wildtrack, 7 cameras at 1920 × 1080, 400 frames annotated at 2 fps. As in MVDet, the first 360 frames
  are for training and the last 40 (frames 1800–1995, 20 s) are the test set.
- **Three test settings:**
  1. all 7 cameras working;
  2. cameras removed for the whole sequence: for each size from 7 down to 1, every camera subset or 10 random
     ones (55 subsets in total);
  3. cameras failing during tracking: 3 cameras go offline one at a time at random moments, 10 random schedules.
- **No tuning on the test set:** every threshold and tracker parameter was chosen on training frames; the tuned
  values are in `outputs/results/*.json`.

**Metrics.** Detection is scored on the ground with a 0.5 m match radius, tracking with 1 m.

| Metric | Meaning |
|---|---|
| MODA | detection accuracy: 1 − (missed people + false detections) / people present |
| MODP | how precisely matched detections are placed (100 = exactly on the person) |
| Precision / Recall | share of detections that are correct / share of people that are found |
| IDF1 | how consistently each person keeps the same track ID over the sequence |
| MOTA | tracking accuracy: misses, false positives and ID switches combined |
| ID switches | how often a person's track ID changes |

## Results

### All 7 cameras working

| Method | MODA | MODP | Precision | Recall | IDF1 | MOTA | ID switches |
|---|---|---|---|---|---|---|---|
| Late fusion (YOLO per view) | 61.8 | 62.3 | 80.4 | 81.7 | 71.3 | 59.1 | 38 |
| Run A: MVDet | 84.0 | 72.8 | 92.2 | 91.8 | 84.1 | 80.1 | 25 |
| Run B: + aug + DropView | 83.2 | 74.3 | **95.7** | 87.1 | 85.8 | 80.3 | **7** |
| Run C: + DropView | 84.5 | **75.2** | 92.8 | 91.6 | 87.2 | 83.2 | 13 |
| Run D: + aug | **86.8** | 74.4 | 92.1 | **95.0** | **88.0** | **85.4** | 21 |

Tracking uses the plain tracker here (with all cameras working, the visibility-aware one gives the same output).

### Cameras removed

MODA, mean over the camera subsets of each size:

| Method | 7 cams | 6 | 5 | 4 | 3 | 2 | 1 cam |
|---|---|---|---|---|---|---|---|
| Late fusion | 61.8 | 59.8 | 53.4 | 51.1 | 44.1 | 38.6 | **19.3** |
| Run A: MVDet | 84.0 | 76.0 | 56.3 | 43.3 | 19.8 | 6.2 | 0.9 |
| Run B: + aug + DropView | 83.2 | 79.7 | 74.1 | 60.8 | 53.4 | 37.4 | 9.7 |
| Run C: + DropView | 84.5 | **81.3** | **75.7** | **67.0** | **55.7** | **43.9** | 13.6 |
| Run D: + aug | **86.8** | 80.3 | 62.5 | 48.3 | 26.7 | 6.4 | 0.4 |

![MODA and IDF1 vs number of cameras](report/figs/robustness.png)

### Cameras failing during tracking

3 cameras go offline one by one; mean over 10 random failure schedules. The gain is the paired IDF1 difference
(visibility-aware minus plain) on the same schedules.

| Detector | IDF1 plain | IDF1 vis-aware | Gain | Better / worse | p (t-test) | p (Wilcoxon) | ID switches plain → vis-aware |
|---|---|---|---|---|---|---|---|
| Late fusion | 63.5 | 65.9 | **+2.45** | 8 / 2 | 0.016 | 0.0098 | 31.5 → 28.6 |
| Run A | 64.3 | 66.2 | +1.88 | 8 / 1 | 0.036 | 0.012 | 25.4 → 21.3 |
| Run B | 76.2 | 76.7 | +0.49 | 5 / 5 | 0.37 | 0.63 | 10.1 → 9.6 |
| Run C | 78.9 | **80.0** | +1.06 | 7 / 3 | 0.096 | 0.13 | 20.0 → 18.1 |
| Run D | 70.4 | 71.3 | +0.90 | 6 / 3 | 0.059 | 0.074 | 18.0 → 15.7 |

**Which part of the tracker helps?** IDF1 with only one of the two changes switched on:

| Detector | Plain | Adaptive noise only | Longer coasting only | Both (vis-aware) |
|---|---|---|---|---|
| Late fusion | 63.5 | 65.1 | 63.9 | **65.9** |
| Run A | 64.3 | 65.9 | 65.0 | **66.2** |
| Run B | 76.2 | 76.3 | **77.4** | 76.7 |
| Run C | 78.9 | 79.6 | 79.3 | **80.0** |
| Run D | 70.4 | 70.7 | 71.2 | **71.3** |

### Takeaways

- **Fusing views on the ground plane is the biggest win:** every MVDet run beats per-view late fusion by 21–25
  MODA with all cameras.
- **DropView is what makes the detector robust.** With 3 cameras, run C keeps 55.7 MODA while run A drops to 19.8.
  Augmentation alone (run D) gives the best all-camera score but falls almost as fast as run A when cameras are
  missing (26.7 MODA with 3 cameras).
- **The visibility-aware tracker helps most when the detector was not trained for missing cameras** (late fusion,
  run A). Most of its gain comes from trusting detections less in poorly covered areas.
- **Limits.** The test set is 40 frames of one scene. With a single camera, late fusion still beats every MVDet
  model. The tracker gains are consistent but small: after a Bonferroni correction for 5 detectors (p < 0.01),
  only late fusion's gain remains significant, and only under the Wilcoxon test.

## Demo

[`demo.ipynb`](demo.ipynb) walks through the whole system on real test frames: the seven views and the
calibration, what each camera contributes on the ground, the fused heatmap against the ground truth, the YOLO
baseline, DropView with three cameras, tracking with IDs, and a live camera-failure run comparing the two trackers.

It needs the dataset, the `run_a` and `run_c` checkpoints and the cached YOLO boxes (see below). On a GPU it
runs in a few minutes and writes only to `outputs/demo/`:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace demo.ipynb
```

## Getting started

**Requirements:** Linux, an NVIDIA GPU with 8 GB of memory, and [uv](https://docs.astral.sh/uv/) (Python 3.13).

```bash
uv sync        # installs PyTorch (CUDA 12.8 build), kornia, motmetrics, ultralytics, ...
```

**Data.** Download Wildtrack from the [EPFL CVLab page](https://www.epfl.ch/labs/cvlab/data/data-wildtrack/)
and place it like this (`gt.txt` is created automatically on first use):

```
data/Wildtrack/
├── Image_subsets/            C1/ … C7/, one PNG per annotated frame
├── annotations_positions/    one JSON per annotated frame
└── calibrations/             extrinsic/ and intrinsic_zero/
```

**Not in git:** model checkpoints (`outputs/checkpoints/<run>/epoch_10.pth`), detections
(`outputs/detections/`) and YOLO weights. They are recreated by the commands below; the YOLO weights are
downloaded by Ultralytics on first use.

## Reproducing the results

```bash
# 1. Train the four detectors (about 45-55 min each on an RTX 5050 Laptop GPU)
uv run python train.py --run run_a                    # plain MVDet
uv run python train.py --run run_b --aug --dropview
uv run python train.py --run run_c --dropview
uv run python train.py --run run_d --aug
#    quick checks first: train.py --memtest (memory) and train.py --smoke (one short epoch)

# 2. Detect on the test frames for all 127 camera subsets (repeat for run_b, run_c, run_d)
uv run python infer.py --run run_a

# 3. Late-fusion baseline (YOLO on CPU; boxes are cached in outputs/detections/late_fusion/raw/)
uv run python baseline.py --tune                       # pick conf and merge radius on train frames
uv run python baseline.py                              # score the test frames

# 4. Tracker tuning on train frames (optional: the tuned values are already in outputs/results/)
uv run python tracker.py --tune
uv run python baseline.py --detect-frames 400:600 1200:1400
uv run python tracker.py --tune-vis

# 5. Track a single detection file
uv run python tracker.py --dets outputs/detections/run_a/C1234567/test.txt
uv run python tracker.py --dets outputs/detections/late_fusion/C135/test.txt --vis-aware --cams 1,3,5

# 6. Rebuild every table and figure from the saved detections
uv run jupyter nbconvert --to notebook --execute --inplace analysis.ipynb
```

## Repository layout

```
train.py          MVDet training (--aug, --dropview, --resume, --memtest, --smoke)
infer.py          detection on every camera subset, camera-failure schedules
baseline.py       late-fusion baseline (YOLO per view -> ground points -> merge)
tracker.py        Kalman + Hungarian tracker, visibility-aware mode, evaluation, experiments
geometry.py       ground <-> image conversions (wraps MVDet's calibration code)
render.py         plotting helpers and the failure GIF
demo.ipynb        end-to-end demo on real test frames
analysis.ipynb    builds every table and figure from saved detections
mvdet/            vendored MVDet code (with our fixes, see below)
outputs/results/  result tables (CSV, LaTeX), tuned parameters, training logs
report/figs/      figures used in the report
NOTES.md          geometry and method details
```

## Implementation notes

- **NaN fix.** One ground cell lies on camera C3's horizon, where MVDet's original perspective warp divides by
  almost zero and produced NaN on every training step. The warp is now a `grid_sample` on sampling grids
  precomputed once per camera, with horizon and behind-camera cells masked to zero.
- **Training setup.** bf16 mixed precision, frozen ResNet stem and first block, SGD with a one-cycle schedule
  (max lr 0.1), 10 epochs, batch size 1, gradient clipping, and a guard that skips non-finite steps. Peak GPU
  memory is about 6.6 GB.
- **Fast subset inference.** For each test frame the seven views are projected once; each of the 127 camera
  subsets then only zeroes the missing views and re-runs the small BEV head.
- **Evaluation.** MVDet's Python MODA code, changed so that frames with no detections count as misses (the original
  skipped them, which inflated scores for subsets where the model finds nobody).
- **Comparison with the MVDet paper.** Our run A reaches 84.0 MODA against 88.2 in the paper. We use MVDet's Python
  evaluation, which its authors note scores 0–2 points below their MATLAB tool, and our training setup differs:
  bf16, a single training seed, and frozen first ResNet layers that keep their random initial values (the backbone
  is not ImageNet-initialised). Loading pretrained weights would likely improve every run.

## Credits

- T. Chavdarova et al., *WILDTRACK: A Multi-camera HD Dataset for Dense Unscripted Pedestrian Detection*, CVPR 2018.
- Y. Hou, L. Zheng, S. Gould, *Multiview Detection with Feature Perspective Transformation* (MVDet), ECCV 2020.
  Code vendored in `mvdet/` from [hou-yz/MVDet](https://github.com/hou-yz/MVDet).
- J. Vora et al., *Bringing Generalization to Deep Multi-View Pedestrian Detection* (GMVD, source of DropView),
  WACV Workshops 2023.
- M. Engilberge et al., *Two-level Data Augmentation for Calibrated Multi-view Detection* (MVAug), WACV 2023.
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) for the late-fusion baseline (AGPL-3.0).
