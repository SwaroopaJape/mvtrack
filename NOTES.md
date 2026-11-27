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
