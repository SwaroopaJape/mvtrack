# mvtrack: multi-camera pedestrian detection and tracking on Wildtrack

mvtrack detects pedestrians on the ground plane from the 7 Wildtrack cameras with MVDet (per-view
ResNet-18 features warped to a bird's-eye-view grid and fused there) and tracks them with a Kalman filter
and Hungarian matching. A visibility-aware variant of the tracker adapts its measurement noise and its
coasting budget to how many active cameras still see each ground cell, for sequences where cameras fail
partway through. A late-fusion baseline (per-view YOLO detections projected to the ground) is included
for comparison.

## Results

Wildtrack test split (last 40 annotated frames), all 7 cameras. Detection metrics use MVDet's Python
evaluation (50 cm match radius); tracking uses the plain tracker at a 1 m match threshold.

| Method | MODA | MODP | P | R | IDF1 | MOTA |
|---|---|---|---|---|---|---|
| Late fusion (YOLO) | 61.8 | 62.3 | 80.4 | 81.7 | 71.3 | 59.1 |
| Run A | 84.0 | 72.8 | 92.2 | 91.8 | 84.1 | 80.2 |
| Run B | 83.2 | 74.3 | 95.7 | 87.1 | 85.8 | 80.3 |
| Run C | 84.5 | 75.2 | 92.8 | 91.6 | 87.2 | 83.2 |
| Run D | 86.8 | 74.4 | 92.1 | 95.0 | 88.0 | 85.4 |

Dynamic camera failure: 3 of the 7 cameras go offline one at a time during the test sequence (10 seeds).
IDF1 as mean ± sd (n = 10 seeds, sample sd); gain is visibility-aware minus plain; p from a paired
t-test and a Wilcoxon signed-rank test, both two-sided (`outputs/results/dynamic_failure_tests.csv`).
Better/worse counts seeds where visibility-aware IDF1 is higher/lower than plain (ties not shown).

| Detector | IDF1 plain | IDF1 visibility-aware | Gain | Better/worse | p (t-test) | p (Wilcoxon) |
|---|---|---|---|---|---|---|
| Late fusion (YOLO) | 63.5 ± 4.2 | 65.9 ± 3.7 | +2.45 ± 2.61 | 8/2 | 0.016 | 0.010 |
| Run A | 64.3 ± 14.0 | 66.2 ± 14.1 | +1.88 ± 2.41 | 8/1 | 0.036 | 0.012 |
| Run B | 76.2 ± 6.5 | 76.7 ± 5.9 | +0.49 ± 1.62 | 5/5 | 0.367 | 0.625 |
| Run C | 78.9 ± 5.5 | 80.0 ± 4.7 | +1.06 ± 1.81 | 7/3 | 0.096 | 0.131 |
| Run D | 70.4 ± 10.7 | 71.3 ± 11.2 | +0.90 ± 1.32 | 6/3 | 0.059 | 0.074 |

Robustness to the number of cameras (mean ± sd over k camera subsets of each size; k is in
`outputs/results/robustness.csv`):

![Robustness vs number of cameras](report/figs/robustness.png)

Tracking through camera failures:

![Camera failure demo](report/figs/demo_failure.gif)

Example seed 8, chosen as the largest of 10 (ID switches 39 → 28); the median reduction is 3.5. Camera
positions are approximate; C1 and C4 are drawn apart for legibility.

## Method in brief

**Pipeline.** Each of the 7 views (resized to 720 × 1280) goes through a shared ResNet-18 with dilated
last stages. Its feature map is upsampled to 270 × 480 and warped to a 120 × 360 bird's-eye-view (BEV) grid
(10 cm cells over the 12 m × 36 m area). The 7 warped feature maps and 2 coordinate channels are
concatenated, and a 3-layer dilated convolutional head predicts a ground occupancy heatmap. A per-view head
predicts head and foot heatmaps as an auxiliary loss (Gaussian-smoothed MSE, as in MVDet). Detections are
heatmap cells above 0.4 followed by NMS with a 50 cm radius. The tracker works on these ground positions.

**Training.** bf16 autocast for the network, with the BEV warp and the loss in fp32. ResNet-18 conv1, bn1
and layer1 are frozen (BN in eval mode). SGD (momentum 0.5, weight decay 5e-4) with OneCycleLR (max lr 0.1)
for 10 epochs at batch size 1, gradient-norm clipping at 10, and a guard that skips non-finite steps.

**2 × 2 training design.** Four runs cross two training-time options:

| Run | `--aug` | `--dropview` |
|---|---|---|
| A | no | no |
| B | yes | yes |
| C | no | yes |
| D | yes | no |

The exact command, seed and git commit of each run are recorded in `outputs/results/run_{a,b,c,d}_meta.txt`.

- `--aug`: per-view photometric changes (brightness, contrast, saturation, slight blur), a per-view random
  resized crop (area 0.8 to 1.0, aspect kept) with the image targets and the per-sample BEV sampling grid
  transformed accordingly, and a horizontal flip of the BEV features and BEV target (p = 0.5).
- `--dropview`: each view is dropped with p = 0.25 (at least one kept); dropped views contribute zero BEV
  features and no image-head loss.

**Horizon NaN fix.** With kornia's `warp_perspective`, one BEV cell of camera C3 lies almost exactly on that
camera's horizon (homogeneous w ≈ -1.9e-4) and produced a NaN in every forward pass. The warp is now a
`grid_sample` on sampling grids precomputed once per camera from the calibration, in fp32. Cells with
w ≤ 1e-6 (behind the camera or on its horizon) are pointed outside the image, so they read exactly zero.
On valid cells the grids match kornia run in float64 to within 1.7e-4.

**Tracker.** Constant-velocity Kalman filter on the ground plane in metres, state `[x, y, vx, vy]`,
`dt = 0.5 s` (annotations are at 2 fps). Association: Euclidean distance between predicted tracks and
detections, gated at `gate_m`, solved with `scipy.optimize.linear_sum_assignment`. A new detection starts a
tentative track, confirmed after `n_init` hits; a confirmed track coasts on misses and is deleted after
more than `max_misses` consecutive misses. Only confirmed, matched tracks are output.

**Visibility-aware tracker.** `coverage(cell, cams)` is the number of cameras in `cams` whose image contains
the centre of the 10 cm map cell and that the cell is in front of. At a position, with `cov_all` the
coverage with all 7 cameras and `cov_active` the coverage with the cameras active at that frame:

- coverage factor `f = cov_all(cell) / max(cov_active(cell), 1)` (≥ 1; grows where cameras failed);
- measurement noise at a detection: `R' = f^α · R` (also used for the initial position covariance);
- miss budget at a track's predicted position:
  `max_misses' = min(max_misses + round(k · (f − 1)), max(max_misses_cap, max_misses))`.

With all 7 cameras active `f = 1` everywhere, so the tracker is identical to the plain one (checked:
identical tracks and metrics on late fusion). α, k and `max_misses_cap` are tuned on train frames under
simulated camera failures.

**Late-fusion baseline.** Pretrained Ultralytics `yolo26m`, person class, run per view on CPU. The
bottom-centre of each box is projected to the ground through the camera homography, and points within a
radius r of each other are merged greedily into one detection (their mean). The confidence threshold and r
are tuned on train frames.

## Setup

Requirements: Linux, an NVIDIA GPU with at least 8 GB, and [uv](https://docs.astral.sh/uv/). Python 3.13
is pinned in `.python-version`.

```bash
uv sync
```

`pyproject.toml` installs PyTorch and torchvision from the PyTorch CUDA 12.8 index (`cu128`). RTX 50-series
(Blackwell) GPUs need CUDA 12.8 or newer builds; older wheels do not run on them.

**Wildtrack.** Download the dataset from the EPFL CVLab Wildtrack page and extract it so that the folders
are laid out like this:

```
data/Wildtrack/
  Image_subsets/C1 ... C7/        401 PNG frames per camera (00000000.png ... 00002000.png), 2807 in total
  annotations_positions/          400 JSON files (frames 0, 5, ..., 1995)
  calibrations/
    extrinsic/                    7 extr_*.xml
    intrinsic_original/           7 intr_*.xml
    intrinsic_zero/               7 intr_*.xml (21 calibration files in total)
  README.txt  rectangles.pom  WILDTRACK.pdf
```

If `unzip` warns about the archive's header, extract it with 7-Zip instead (`7z x <archive>.zip`). `gt.txt`
in `data/Wildtrack/` is generated by MVDet's dataset class on first use.

## How to run

All commands run from the repository root. `uv run` uses the project environment; with the virtual
environment activated, `python` works the same.

1. **Projection check.** Open `analysis.ipynb` and run section 1. It projects every annotated ground point
   into the 7 views and writes `outputs/figs/proj_check_<frame>.png`; the dots should sit on the feet.

2. **Memory test.** 20 training iterations at batch size 1 with the real optimizer and schedule; prints the
   loss, lr and gradient norm per iteration and the peak GPU memory (about 6.6 GB on an 8 GB RTX 5050 Laptop
   GPU).
   ```bash
   uv run python train.py --memtest
   ```

3. **Smoke test.** One epoch capped at 20 iterations plus a full test evaluation; writes
   `outputs/results/smoke_log.csv`.
   ```bash
   uv run python train.py --smoke
   ```

4. **Training runs.** 10 epochs each, about 5 min per epoch including the test pass. Checkpoints go to
   `outputs/checkpoints/<run>/` (`epoch_XX.pth` weights and `last.pth` for resuming), per-epoch metrics to
   `outputs/results/<run>_log.csv`. Use tmux or similar for long runs.
   ```bash
   uv run python train.py --run run_a                       # plain
   uv run python train.py --run run_b --aug --dropview      # augmentation + DropView
   uv run python train.py --run run_c --dropview            # DropView
   uv run python train.py --run run_d --aug                 # augmentation
   uv run python train.py --run run_a --resume              # continue a run from its last.pth
   ```
   Other options: `--epochs`, `--lr`, `--seed`, `-j/--num_workers`, `--cls_thres`, `--log_interval`,
   `--device`, `--root`.

5. **Inference on all camera subsets.** Loads `outputs/checkpoints/<run>/epoch_10.pth`, warps each test
   frame's 7 views once, then runs the BEV head for each of the 127 non-empty camera subsets. Writes
   `outputs/detections/<run>/<subset>/test.txt` (subset tags like `C1234567`, `C135`) and
   `heatmaps.npz` for the all-camera subset. It checks the all-camera MODA against the last row of the
   run's CSV (tolerance 0.15) and exits with an error on a mismatch. Default fp32 with deterministic cuDNN;
   about 14 to 20 min per run.
   ```bash
   uv run python infer.py --run run_a
   uv run python infer.py --run run_a --subsets C1234567,C135   # only some subsets
   ```
   Other options: `--epoch`, `--bf16`, `--device`.

6. **Late-fusion baseline.** YOLO runs on CPU (about 1 s per image) and caches raw boxes in
   `outputs/detections/late_fusion/raw/`, so each frame is detected once. Tune on train frames first, then
   score the test frames.
   ```bash
   uv run python baseline.py --tune               # conf threshold and fusion radius on 40 train frames
   uv run python baseline.py                      # test, all 7 cameras
   uv run python baseline.py --cams 1,3,5         # test, cameras C1, C3, C5 only
   ```
   Other options: `--conf`, `--radius` (override the tuned values), `--imgsz`, `--threads`, and
   `--detect-frames START:END [START:END ...]`, which only runs and caches YOLO for the annotated frames in
   `[START, END)` and exits.

7. **Tracker.**
   ```bash
   uv run python tracker.py --sanity              # GT positions as detections on the test frames
   uv run python tracker.py --tune                # gate_m, n_init, max_misses on noisy GT (train frames)
   uv run python tracker.py --dets outputs/detections/run_a/C1234567/test.txt
   uv run python tracker.py --dets outputs/detections/late_fusion/C135/test.txt --vis-aware --cams 1,3,5
   ```
   `--thr` sets the match thresholds in metres (default `1.0 0.5`).

   `--tune-vis` tunes α, k and `max_misses_cap` under simulated camera failures on two train segments
   (frames 400 to 595 and 1200 to 1395) with late-fusion detections. Those frames need YOLO boxes first:
   ```bash
   uv run python baseline.py --detect-frames 400:600 1200:1400
   uv run python tracker.py --tune-vis
   ```

8. **Analysis notebook.** Reads cached outputs only (no training or inference) and picks up every run that
   has detections in `outputs/detections/`. Writes the tables to `outputs/results/` and the figures to
   `report/figs/` (PDF and PNG).
   ```bash
   uv run jupyter nbconvert --to notebook --execute --inplace analysis.ipynb
   ```

## What's in the repo

Git tracks code and summaries only: nothing per-frame, and nothing that needs a checkpoint to regenerate.

- **Tracked:** all code, `README.md`, `NOTES.md`, `pyproject.toml`, `uv.lock`, `.gitignore`,
  `analysis.ipynb` (outputs cleared), `report/figs/` and `report/main.tex`, and the summary files directly
  in `outputs/results/`:
  - `main_table.{csv,tex}`, `robustness.csv`, `robustness_subsets.csv`, `dynamic_failure*.{csv,tex}`,
    `ablation*.{csv,tex}`, `late_fusion_test.csv`
  - tuned parameters (`late_fusion_params.json`, `tracker_params.json`, `tracker_vis_params.json`) and
    their tuning grids (`late_fusion_tune_*.csv`, `tracker_tune.csv`, `tracker_vis_tune.csv`)
  - `run_{a,b,c,d}_log.csv` (per-epoch training metrics) and `run_{a,b,c,d}_meta.txt` (command, seed,
    git HEAD)
- **Not tracked (regenerate):** `data/`, `.tmp/`, `outputs/checkpoints/`, `outputs/detections/`,
  `outputs/weights/`, `outputs/figs/`, the per-frame dumps in `outputs/results/<run>/`, and everything from
  `--smoke`.

To regenerate everything that is not tracked, in order (times on one RTX 5050 Laptop GPU and its CPU):

| Step | Command | Writes | Time |
|---|---|---|---|
| 1. Train | `uv run python train.py --run run_a` (and B to D, see "How to run") | `outputs/checkpoints/<run>/`, `outputs/results/<run>_log.csv` | about 45 to 55 min per run (GPU) |
| 2. Infer | `uv run python infer.py --run run_a` (and B to D) | `outputs/detections/<run>/<subset>/` | about 14 to 20 min per run (GPU) |
| 3. YOLO cache | `uv run python baseline.py --tune`, `uv run python baseline.py`, `uv run python baseline.py --detect-frames 400:600 1200:1400` | `outputs/weights/yolo/`, `outputs/detections/late_fusion/` | about 1 s per image, about 18 min for the 1051 cached images (CPU) |
| 4. Notebook | `uv run jupyter nbconvert --to notebook --execute --inplace analysis.ipynb` | `outputs/results/*` tables, `report/figs/` | under 1 min (CPU, reads cached detections) |

Steps 2 and 3 are independent. Step 4 needs both. The tuned parameter files are tracked, so steps 1 to 4
reproduce the tables without retuning; the tuning commands are in "How to run".

## Repository layout

```
geometry.py         thin wrappers around MVDet's Wildtrack geometry (grid, world, pixel conversions)
train.py            training entry point (--memtest, --smoke, --run, --aug, --dropview, --resume)
infer.py            detection-output layout, camera subsets, failure schedules, model inference
baseline.py         late-fusion baseline (YOLO per view, ground projection, greedy fusion)
tracker.py          Kalman + Hungarian tracker, visibility-aware mode, motmetrics evaluation, experiments
analysis.ipynb      analysis and figures; calls the .py files, never trains
render.py           plotting functions for the notebook and the demo GIF
mvdet/              vendored MVDet (models, datasets, trainer, evaluation)
data/Wildtrack/     the dataset (not in git)
outputs/            checkpoints, detections, weights, figures (not in git, except outputs/results/)
outputs/results/    summary tables, tuned parameters, tuning grids, training logs and run metadata
report/figs/        figures for the report
NOTES.md            notes for the Methods section (geometry, baseline, tracker formulas)
pyproject.toml      dependencies (uv), PyTorch from the cu128 index
```

## Reproducibility

- Split: MVDet's split of the 400 annotated frames. Train = frames 0 to 1795 (360 frames), test = the last
  40 annotated frames (1800 to 1995).
- All tuning uses train frames only: the late-fusion confidence threshold and radius (40 train frames), the
  tracker's `gate_m`, `n_init` and `max_misses` (noisy ground truth on all 360 train frames), and the
  visibility-aware α, k and `max_misses_cap` (two 40-frame train segments). The test split is scored once
  with the chosen values.
- Seeds: training `--seed 1` (torch and numpy), with the shuffle order reseeded with `seed + epoch` so a
  resumed run sees the same order. Camera-subset sampling for the robustness curves uses seed 0. Simulated
  camera failures use seeds 0 to 9 on the test split and 100 to 109 for tuning. Noisy-GT tracker tuning uses
  seeds 0 and 1.
- Inference runs in fp32 with deterministic cuDNN and reproduces the trainer's final-epoch MODA.
- Evaluation: MVDet's Python MODA evaluation, changed so that every evaluated frame counts. Frames without
  any detection count all their ground-truth people as misses (the original only scored frames that had
  detections).

## Credits

- **Wildtrack** dataset: T. Chavdarova et al., "WILDTRACK: A Multi-camera HD Dataset for Dense Unscripted
  Pedestrian Detection", CVPR 2018. See the dataset's README for its terms of use.
- **MVDet**: Y. Hou, L. Zheng, S. Gould, "Multiview Detection with Feature Perspective Transformation",
  ECCV 2020 (https://github.com/hou-yz/MVDet). Vendored in `mvdet/`. No license file upstream; used for academic purposes with attribution.
  Changes made here:
  - `datasets/Wildtrack.py`, `datasets/MultiviewX.py`: `np.prod` fix for numpy 2.
  - `models/persp_trans_detector.py`: kornia `warp_perspective` replaced by precomputed fp32 sampling grids
    (horizon cells masked); per-sample grids for cropped images, a DropView mask and a BEV flip in
    `forward`; `forward` split into `precomputed_world_feature` and `bev_head` for subset inference.
  - `evaluation/pyeval/evaluateDetection.py`: loads one-row files correctly (`ndmin=2`) and evaluates every
    given frame, not only frames with detections.
  - `evaluation/pyeval/CLEAR_MOD_HUN.py`: frame count taken from both ground truth and detections.
- **DropView** follows GMVD: J. Vora, S. Dutta, K. Jain, S. Karthik, V. Gandhi, "Bringing Generalization
  to Deep Multi-View Pedestrian Detection", WACV Workshops 2023.
- **Per-view augmentation with consistent geometry** follows MVAug: M. Engilberge, H. Shi, Z. Wang,
  P. Fua, "Two-level Data Augmentation for Calibrated Multi-view Detection", WACV 2023.
- **YOLO** for the late-fusion baseline: Ultralytics (https://github.com/ultralytics/ultralytics), AGPL-3.0.
