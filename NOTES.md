# Notes (for the Methods section)

## Geometry

All values below are taken from `mvdet/multiview_detector/datasets/Wildtrack.py`,
`mvdet/multiview_detector/utils/projection.py` and `frameDataset.py`.
`geometry.py` only wraps these functions.

- **World units:** centimetres, for both the calibration (tvec) and the
  position annotations. The ground plane is Z = 0.
- **Cameras / images:** 7 cameras (C1–C7 = CVLab1–4, IDIAP1–3), 1080 × 1920 (H × W).
  `num_frame = 2000`. Annotated frames are the files in `annotations_positions/`.
- **Grid size:** `worldgrid_shape = [480, 1440]` (N_row × N_col), ij-indexing:
  x ∈ [0, 480) is the row index, y ∈ [0, 1440) is the column index.
- **Cell size:** 2.5 cm.
- **Origin offset:** grid cell (0, 0) is at world (−300, −900) cm.
  This gives a ground area of x ∈ [−300, 900) cm, y ∈ [−900, 2700) cm, i.e. 12 m × 36 m.
- **positionID → grid:**
  `grid_x = pos % 480`, `grid_y = pos // 480`
  (inverse: `pos = grid_x + 480 * grid_y`).
- **grid → world:** `X = −300 + 2.5 · grid_x`, `Y = −900 + 2.5 · grid_y`, i.e. in homogeneous form
  `[X, Y, 1]ᵀ = M · [grid_x, grid_y, 1]ᵀ` with
  `M = worldgrid2worldcoord_mat = [[2.5, 0, −300], [0, 2.5, −900], [0, 0, 1]]`.
- **Calibration:** intrinsics `K` from `calibrations/intrinsic_zero/intr_*.xml`
  (`camera_matrix`, zero-distortion version, which matches the undistorted
  `Image_subsets` frames). Extrinsics from `calibrations/extrinsic/extr_*.xml`:
  `rvec` → `R` via `cv2.Rodrigues`, `tvec` → `t` (cm). `[R | t]` is world → camera.
- **Projection (world ground point → pixel in camera k):**
  `s · [u, v, 1]ᵀ = K_k [r1 r2 t]_k · [X, Y, 1]ᵀ`.
  Here `[r1 r2 t]` is `[R | t]` with the third column (the Z column) removed, because Z = 0.
  That makes it a 3 × 3 homography `H_k = K_k [r1 r2 t]_k`. Pixel = first two components divided by the third.
  The inverse (pixel → ground) is `H_k⁻¹` (`get_worldcoord_from_imagecoord`).
- **MVDet's BEV feature map (frameDataset defaults):** `grid_reduce = 4` → 120 × 360 map
  (10 cm cells); `img_reduce = 4` → 270 × 480 image features. Train/test split
  `train_ratio = 0.9` over `range(num_frame)`: frames < 1800 train, ≥ 1800 test.
  Image → BEV warp matrix per camera (`PerspTransDetector`):
  `proj_k = map_zoom · P · (K_k [r1 r2 t]_k · M)⁻¹ · img_zoom`.
  Here `P = [[0,1,0],[1,0,0],[0,0,1]]` swaps x and y, because the grid is ij-indexed but the
  warp works in image (column, row) order. `map_zoom = diag(1/4, 1/4, 1)` and
  `img_zoom = diag(4, 4, 1)`. The result is passed to `kornia.geometry.transform.warp_perspective`.

## Late-fusion baseline (`baseline.py`)

- **Detector:** pretrained Ultralytics `yolo26m` (COCO), person class only, CPU, inference size 1280
  (long side), on each of the selected views independently. Raw boxes are cached down to conf 0.05.
- **Projection:** each box's bottom-centre `((x1 + x2) / 2, y2)` is taken as the feet and mapped to the
  ground with `H_k⁻¹` (`geometry.pixel_to_world`). Points outside the 480 × 1440 grid are dropped
  (float grid coordinates, so slightly negative ones are not truncated into the grid).
- **Fusion:** greedy, in world cm. Points are sorted by confidence; the most confident unassigned point
  absorbs every unassigned point within radius `r`, and the detection is their mean. Single-view
  detections are kept. Output is MVDet's res format `frame grid_x grid_y`.
- **Tuning:** confidence threshold and `r` by grid search on 40 train frames (every 9th of frames
  0–1795), maximising MODA; the test split is scored once with the chosen values. The same values are
  used for camera subsets (`--cams`).

## Tracker (`tracker.py`)

- **State and units:** ground plane, metres (grid → cm via `geometry.grid_to_world`, then / 100).
  State `[x, y, vx, vy]`; one step is one annotated frame, `dt = 0.5 s` (annotations every 5 frame
  indices, 2 fps).
- **Kalman filter (constant velocity):**
  `F = [[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]]`, `H = [[1,0,0,0],[0,1,0,0]]`.
  Process noise from white acceleration: `Q = G Gᵀ σ_a²` with `G = [[dt²/2,0],[0,dt²/2],[dt,0],[0,dt]]`,
  `σ_a = 1 m/s²`. Measurement noise `R = σ_m² I`, `σ_m = 0.15 m`.
  New tracks start at the detection with zero velocity, `P₀ = diag(σ_m², σ_m², 1.5², 1.5²)`.
  Update uses the Joseph form `P = (I − KH) P (I − KH)ᵀ + K R Kᵀ`.
- **Association:** cost = Euclidean distance between predicted track position and detection;
  pairs farther than `gate_m` get cost 10⁶ and are rejected after `scipy.optimize.linear_sum_assignment`.
- **Lifecycle:** an unmatched detection starts a tentative track; it is confirmed after `n_init` hits.
  A tentative track is deleted on its first miss. A confirmed track coasts (predict only) on misses and
  is deleted after more than `max_misses` consecutive misses. Output: confirmed tracks that were
  matched in the current frame (coasting tracks are not output).
- **Visibility-aware mode (`--vis-aware`):** `coverage(cell, cams)` = number of cameras in `cams` whose
  image contains the centre of the 10 cm map cell and that the cell is in front of (camera depth > 0, the
  same criterion as the model's sampling-grid valid mask). At a position, with `cov_all` the coverage with
  all 7 cameras and `cov_active` the coverage with the cameras active at that frame:
  - coverage factor `f = cov_all(cell) / max(cov_active(cell), 1)` (≥ 1; grows where cameras failed);
  - measurement noise at a detection: `R' = f^α · R` (also used for the initial position covariance);
  - miss budget at a track's predicted position:
    `max_misses' = min(max_misses + round(k · (f − 1)), max(max_misses_cap, max_misses))`.
  With all 7 cameras active `f = 1` everywhere, so the tracker is identical to the plain one (checked:
  identical tracks and metrics on late fusion). Camera failures update `cov_active` per frame; `cov_all`
  stays fixed. α, k and `max_misses_cap` are tuned on train frames under dynamic failure (below).
- **Dynamic camera failure:** on a 40-frame sequence, 3 cameras go offline one at a time, permanently, at
  distinct random frames in the middle 70 % of the sequence; each frame uses the detections of the cameras
  still active. Scored against the all-camera GT. Test: failure seeds 0–9 on the 40 test frames.
- **Visibility-aware tuning:** α ∈ {0, 0.5, 1, 2, 3, 4}, k ∈ {0, 1, 2, 4, 6, 8}, `max_misses_cap` ∈ {max_misses + 2,
  max_misses + 5, 12}, maximising mean IDF1 (1 m) over failure seeds 100–109 on two 40-frame train
  segments (frames 400–595 and 1200–1395) with late-fusion detections; plain parameters fixed.
- **Tuning:** `gate_m ∈ {0.5, 0.75, 1, 1.5, 2}`, `n_init ∈ {1, 2, 3}`, `max_misses ∈ {0, 1, 2, 3, 5}`,
  maximising mean IDF1 (1 m threshold) over 2 noise seeds on all 360 train frames, with detections made
  from GT: Gaussian position noise σ = 0.15 m per axis, 10 % of people missed per frame, Poisson(1)
  uniform false positives per frame on the 12 m × 36 m area. `σ_m`, `σ_a` are fixed, not tuned.
- **Evaluation:** `motmetrics` with Euclidean ground distance; a GT–hypothesis pair can match only within
  the threshold (1 m main, 0.5 m also reported). GT IDs are `personID` from `annotations_positions`,
  keeping people visible in at least one camera (MVDet's `gt.txt` rule). MOTP is reported as the mean
  matched distance and as `1 − d / threshold`.
