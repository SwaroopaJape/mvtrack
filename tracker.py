"""Ground-plane multi-object tracker: constant-velocity Kalman filter + Hungarian association.

  uv run python tracker.py --sanity                       # GT positions as detections, 40 test frames
  uv run python tracker.py --tune                         # tune gate/n_init/max_misses on noisy GT (train)
  uv run python tracker.py --dets <res.txt> [--vis-aware] [--cams 1,3,5]

Detections are MVDet res files (frame, grid_x, grid_y). Everything inside the tracker is in metres.
Evaluation uses motmetrics with Euclidean ground distance and GT person IDs from annotations_positions.
"""
import argparse
import csv
import json
import os

import motmetrics as mm
import numpy as np
from scipy.optimize import linear_sum_assignment

import geometry

REPO = os.path.dirname(os.path.abspath(__file__))
ANNOT_DIR = os.path.join(geometry.DATA_ROOT, 'annotations_positions')
RESULTS_DIR = os.path.join(REPO, 'outputs', 'results')
PARAMS_PATH = os.path.join(RESULTS_DIR, 'tracker_params.json')
NUM_CAM = 7
IMG_H, IMG_W = 1080, 1920
GRID_SHAPE = (480, 1440)
# Coverage is computed on MVDet's 120 x 360 BEV map (4 grid cells = 10 cm per map cell).
COVER_REDUCE = 4
# Annotated frames are 5 indices apart; Wildtrack is annotated at 2 fps, so one step is 0.5 s.
FRAME_STEP = 5
DT = 0.5
TRAIN_FRAMES = list(range(0, 1800, FRAME_STEP))
TEST_FRAMES = list(range(1800, 2000, FRAME_STEP))
DEFAULTS = {'gate_m': 1.0, 'n_init': 2, 'max_misses': 2, 'meas_std_m': 0.15, 'accel_std': 1.0}
# Visibility-aware mode: the max_misses scale factor is capped at this value.
MAX_MISS_SCALE = 3.0
# Cost for gated-out pairs; any pair at this cost is rejected after the assignment.
BIG = 1e6


class KalmanCV:
  """Constant-velocity Kalman filter, state [x, y, vx, vy] (m, m/s), measurement [x, y] (m)."""

  def __init__(self, dt=DT, accel_std=1.0, meas_std=0.15, init_vel_std=1.5):
    self.F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
    self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)
    # White-noise acceleration model: Q = G G^T accel_std^2, G = [[dt^2/2, 0], [0, dt^2/2], [dt, 0], [0, dt]].
    G = np.array([[dt ** 2 / 2, 0], [0, dt ** 2 / 2], [dt, 0], [0, dt]])
    self.Q = G @ G.T * accel_std ** 2
    self.R = np.eye(2) * meas_std ** 2
    self.init_vel_std = init_vel_std

  def initiate(self, z, r_scale=1.0):
    x = np.array([z[0], z[1], 0.0, 0.0])
    P = np.diag([self.R[0, 0] * r_scale, self.R[1, 1] * r_scale, self.init_vel_std ** 2, self.init_vel_std ** 2])
    return x, P

  def predict(self, x, P):
    return self.F @ x, self.F @ P @ self.F.T + self.Q

  def update(self, x, P, z, r_scale=1.0):
    R = self.R * r_scale
    S = self.H @ P @ self.H.T + R
    K = P @ self.H.T @ np.linalg.inv(S)
    x = x + K @ (np.asarray(z, dtype=float) - self.H @ x)
    # Joseph form keeps P symmetric and positive definite.
    I_KH = np.eye(4) - K @ self.H
    P = I_KH @ P @ I_KH.T + K @ R @ K.T
    return x, P


def associate(track_pos, det_pos, gate_m):
  """Hungarian matching on Euclidean distance with gating.
  Returns (matches [(track_idx, det_idx)], unmatched track idxs, unmatched det idxs)."""
  n, m = len(track_pos), len(det_pos)
  if n == 0 or m == 0:
    return [], list(range(n)), list(range(m))
  cost = np.linalg.norm(np.asarray(track_pos)[:, None] - np.asarray(det_pos)[None], axis=2)
  cost[cost > gate_m] = BIG
  rows, cols = linear_sum_assignment(cost)
  matches = [(r, c) for r, c in zip(rows, cols) if cost[r, c] < BIG]
  matched_t = {r for r, _ in matches}
  matched_d = {c for _, c in matches}
  return matches, [i for i in range(n) if i not in matched_t], [j for j in range(m) if j not in matched_d]


def coverage_map(cams):
  """(120, 360) int map: number of cameras in `cams` (0-based) whose image contains each map cell's
  centre, counting only cameras the cell is in front of."""
  rows, cols = GRID_SHAPE[0] // COVER_REDUCE, GRID_SHAPE[1] // COVER_REDUCE
  gi, gj = np.meshgrid(np.arange(rows), np.arange(cols), indexing='ij')
  grid = np.stack([gi.ravel() * COVER_REDUCE + COVER_REDUCE / 2, gj.ravel() * COVER_REDUCE + COVER_REDUCE / 2])
  world = geometry.grid_to_world(grid)
  cover = np.zeros(rows * cols, dtype=int)
  for cam in cams:
    u, v = geometry.world_to_pixel(world, cam)
    inside = (geometry.camera_depth(world, cam) > 0) & (u >= 0) & (u < IMG_W) & (v >= 0) & (v < IMG_H)
    cover += inside
  return cover.reshape(rows, cols)


def metres_to_cell(pos_m):
  """Ground position (m) -> (row, col) index on the 120 x 360 map, clipped to the grid."""
  grid = geometry.world_to_grid(np.asarray(pos_m, dtype=float) * 100)
  i = int(np.clip(grid[0] // COVER_REDUCE, 0, GRID_SHAPE[0] // COVER_REDUCE - 1))
  j = int(np.clip(grid[1] // COVER_REDUCE, 0, GRID_SHAPE[1] // COVER_REDUCE - 1))
  return i, j


class Track:
  def __init__(self, track_id, x, P):
    self.id, self.x, self.P = track_id, x, P
    self.hits, self.misses, self.confirmed = 1, 0, False


class Tracker:
  """Tentative -> confirmed after n_init hits; a confirmed track coasts on misses and is deleted after
  more than max_misses consecutive misses; a tentative track is deleted on its first miss.

  Visibility-aware mode (coverage given): with s = c_max / max(coverage, 1) at a position,
  the measurement noise is R * s and the miss budget is round(max_misses * min(s, MAX_MISS_SCALE))."""

  def __init__(self, gate_m, n_init, max_misses, meas_std_m=0.15, accel_std=1.0, coverage=None):
    self.gate_m, self.n_init, self.max_misses = gate_m, n_init, max_misses
    self.kf = KalmanCV(accel_std=accel_std, meas_std=meas_std_m)
    self.coverage = coverage
    self.c_max = None if coverage is None else max(int(coverage.max()), 1)
    self.tracks = []
    self.next_id = 1

  def scale(self, pos_m):
    if self.coverage is None:
      return 1.0
    return self.c_max / max(int(self.coverage[metres_to_cell(pos_m)]), 1)

  def miss_budget(self, pos_m):
    if self.coverage is None:
      return self.max_misses
    return int(round(self.max_misses * min(self.scale(pos_m), MAX_MISS_SCALE)))

  def step(self, dets):
    """dets (k, 2) in metres. Returns [(track_id, x, y)] for confirmed tracks updated this step."""
    dets = np.asarray(dets, dtype=float).reshape(-1, 2)
    for t in self.tracks:
      t.x, t.P = self.kf.predict(t.x, t.P)
    pred = np.array([t.x[:2] for t in self.tracks]).reshape(-1, 2)
    matches, unmatched_t, unmatched_d = associate(pred, dets, self.gate_m)
    for ti, di in matches:
      t = self.tracks[ti]
      t.x, t.P = self.kf.update(t.x, t.P, dets[di], self.scale(dets[di]))
      t.hits += 1
      t.misses = 0
      if t.hits >= self.n_init:
        t.confirmed = True
    keep = []
    for ti, t in enumerate(self.tracks):
      if ti in unmatched_t:
        t.misses += 1
        if not t.confirmed or t.misses > self.miss_budget(t.x[:2]):
          continue
      keep.append(t)
    for di in unmatched_d:
      x, P = self.kf.initiate(dets[di], self.scale(dets[di]))
      t = Track(self.next_id, x, P)
      t.confirmed = self.n_init <= 1
      self.next_id += 1
      keep.append(t)
    self.tracks = keep
    return [(t.id, t.x[0], t.x[1]) for t in self.tracks if t.confirmed and t.misses == 0]


def run_tracker(dets_by_frame, frames, params, coverage=None):
  """Track over consecutive `frames`. Returns (n, 4) rows: frame, track_id, x_m, y_m."""
  tracker = Tracker(params['gate_m'], params['n_init'], params['max_misses'],
                    params.get('meas_std_m', DEFAULTS['meas_std_m']), params.get('accel_std', DEFAULTS['accel_std']),
                    coverage)
  rows = []
  for frame in frames:
    for tid, x, y in tracker.step(dets_by_frame.get(frame, np.zeros((0, 2)))):
      rows.append((frame, tid, x, y))
  return np.array(rows, dtype=float).reshape(-1, 4)


def load_gt(frames, cams=range(NUM_CAM)):
  """(n, 4) rows frame, person_id, x_m, y_m for people visible in at least one camera of `cams`
  (MVDet's gt.txt rule, restricted to `cams`)."""
  rows = []
  for frame in frames:
    with open(os.path.join(ANNOT_DIR, f'{frame:08d}.json')) as f:
      people = json.load(f)
    for p in people:
      visible = any(not all(p['views'][c][k] == -1 for k in ('xmin', 'xmax', 'ymin', 'ymax')) for c in cams)
      if not visible:
        continue
      x, y = geometry.pos_to_world(p['positionID']) / 100
      rows.append((frame, p['personID'], x, y))
  return np.array(rows, dtype=float).reshape(-1, 4)


def gt_as_dets(gt_rows):
  return {int(f): gt_rows[gt_rows[:, 0] == f, 2:4] for f in np.unique(gt_rows[:, 0])}


def load_dets(res_fpath):
  """MVDet res file (frame, grid_x, grid_y) -> {frame: (k, 2) metres}."""
  res = np.loadtxt(res_fpath, ndmin=2)
  out = {}
  for frame in np.unique(res[:, 0]) if res.size else []:
    grid = res[res[:, 0] == frame, 1:3].T
    out[int(frame)] = (geometry.grid_to_world(grid) / 100).T
  return out


def evaluate(hyp_rows, gt_rows, frames, thr_m=1.0):
  """motmetrics on ground positions: Euclidean distance (m), pairs farther than thr_m cannot match.
  Returns dict with idf1, mota (%), motp_m (mean matched distance), motp_pct (1 - d/thr), switches, ..."""
  acc = mm.MOTAccumulator(auto_id=False)
  for frame in frames:
    g = gt_rows[gt_rows[:, 0] == frame]
    h = hyp_rows[hyp_rows[:, 0] == frame]
    d = np.linalg.norm(g[:, None, 2:4] - h[None, :, 2:4], axis=2) if len(g) and len(h) else \
      np.zeros((len(g), len(h)))
    d[d > thr_m] = np.nan
    acc.update(g[:, 1].astype(int).tolist(), h[:, 1].astype(int).tolist(), d, frameid=frame)
  mh = mm.metrics.create()
  s = mh.compute(acc, metrics=['idf1', 'mota', 'motp', 'num_switches', 'precision', 'recall',
                               'mostly_tracked', 'num_unique_objects', 'num_false_positives', 'num_misses'],
                 name='acc').iloc[0]
  return {'IDF1': s['idf1'] * 100, 'MOTA': s['mota'] * 100, 'MOTP_m': s['motp'],
          'MOTP_pct': (1 - s['motp'] / thr_m) * 100, 'IDsw': int(s['num_switches']),
          'precision': s['precision'] * 100, 'recall': s['recall'] * 100, 'FP': int(s['num_false_positives']),
          'FN': int(s['num_misses']), 'MT': int(s['mostly_tracked']), 'GT_ids': int(s['num_unique_objects'])}


def noisy_dets(gt_rows, seed, pos_std_m=0.15, p_miss=0.1, fp_per_frame=1.0):
  """Synthetic detections from GT: Gaussian position noise, random misses, and uniform false
  positives on the 12 m x 36 m ground area. Used only for tuning on train frames."""
  rng = np.random.default_rng(seed)
  out = {}
  lo = geometry.grid_to_world(np.array([0, 0])) / 100
  hi = geometry.grid_to_world(np.array(GRID_SHAPE)) / 100
  for frame in np.unique(gt_rows[:, 0]):
    pts = gt_rows[gt_rows[:, 0] == frame, 2:4]
    pts = pts[rng.random(len(pts)) >= p_miss]
    pts = pts + rng.normal(0, pos_std_m, pts.shape)
    fps = lo + rng.random((rng.poisson(fp_per_frame), 2)) * (hi - lo)
    out[int(frame)] = np.vstack([pts, fps])
  return out


def tune(seeds=(0, 1), thr_m=1.0):
  """Grid search gate_m x n_init x max_misses on noisy GT of all 360 train frames; best mean IDF1."""
  gt = load_gt(TRAIN_FRAMES)
  dets = [noisy_dets(gt, s) for s in seeds]
  csv_path = os.path.join(RESULTS_DIR, 'tracker_tune.csv')
  best = None
  with open(csv_path, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['gate_m', 'n_init', 'max_misses', 'IDF1', 'MOTA', 'IDsw'])
    for gate in [0.5, 0.75, 1.0, 1.5, 2.0]:
      for n_init in [1, 2, 3]:
        for max_misses in [0, 1, 2, 3, 5]:
          params = dict(DEFAULTS, gate_m=gate, n_init=n_init, max_misses=max_misses)
          ms = [evaluate(run_tracker(d, TRAIN_FRAMES, params), gt, TRAIN_FRAMES, thr_m) for d in dets]
          row = {k: float(np.mean([m[k] for m in ms])) for k in ('IDF1', 'MOTA', 'IDsw')}
          writer.writerow([gate, n_init, max_misses, f'{row["IDF1"]:.2f}', f'{row["MOTA"]:.2f}', f'{row["IDsw"]:.1f}'])
          if best is None or row['IDF1'] > best[1]['IDF1']:
            best = (params, row)
  print(f'tuning grid -> {csv_path}')
  return best


def print_metrics(name, m):
  print(f'{name}: IDF1 {m["IDF1"]:.1f}  MOTA {m["MOTA"]:.1f}  MOTP {m["MOTP_m"] * 100:.1f} cm '
        f'({m["MOTP_pct"]:.1f}%)  IDsw {m["IDsw"]}  prec {m["precision"]:.1f}  recall {m["recall"]:.1f}  '
        f'FP {m["FP"]}  FN {m["FN"]}  MT {m["MT"]}/{m["GT_ids"]}')


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--sanity', action='store_true', help='GT positions as detections on the test frames')
  parser.add_argument('--tune', action='store_true', help='tune on noisy GT detections of the train frames')
  parser.add_argument('--dets', help='MVDet res file (frame, grid_x, grid_y) to track on the test frames')
  parser.add_argument('--vis-aware', action='store_true', help='coverage-scaled R and miss budget')
  parser.add_argument('--cams', default='1,2,3,4,5,6,7', help='1-based active cameras (for --vis-aware)')
  parser.add_argument('--thr', type=float, nargs='+', default=[1.0, 0.5], help='match thresholds (m)')
  args = parser.parse_args()
  cams = sorted(int(c) - 1 for c in args.cams.split(','))
  os.makedirs(RESULTS_DIR, exist_ok=True)

  if args.tune:
    params, row = tune()
    with open(PARAMS_PATH, 'w') as f:
      json.dump(params, f, indent=2)
    print(f'chosen: gate {params["gate_m"]} m, n_init {params["n_init"]}, max_misses {params["max_misses"]}  '
          f'(train IDF1 {row["IDF1"]:.1f}, MOTA {row["MOTA"]:.1f}, IDsw {row["IDsw"]:.1f}) -> {PARAMS_PATH}')
    return
  params = DEFAULTS
  if os.path.exists(PARAMS_PATH) and not args.sanity:
    with open(PARAMS_PATH) as f:
      params = json.load(f)
  coverage = coverage_map(cams) if args.vis_aware else None
  gt = load_gt(TEST_FRAMES)
  if args.sanity:
    dets = gt_as_dets(gt)
  elif args.dets:
    dets = load_dets(args.dets)
  else:
    parser.error('pass --sanity, --tune or --dets <res file>')
  hyp = run_tracker(dets, TEST_FRAMES, params, coverage)
  print(f'params {params}, vis-aware {args.vis_aware}, cams {[c + 1 for c in cams]}')
  for thr in args.thr:
    print_metrics(f'test @ {thr} m', evaluate(hyp, gt, TEST_FRAMES, thr))


if __name__ == '__main__':
  main()
