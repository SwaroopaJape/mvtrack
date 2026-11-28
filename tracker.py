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
  the measurement noise is R * s (adapt_r) and the miss budget is round(max_misses * min(s, MAX_MISS_SCALE))
  (adapt_coast). c_max is fixed from the nominal camera set (the first coverage map, unless given), so
  when cameras fail and set_coverage() lowers coverage, s grows."""

  def __init__(self, gate_m, n_init, max_misses, meas_std_m=0.15, accel_std=1.0, coverage=None,
               adapt_r=True, adapt_coast=True, c_max=None):
    self.gate_m, self.n_init, self.max_misses = gate_m, n_init, max_misses
    self.kf = KalmanCV(accel_std=accel_std, meas_std=meas_std_m)
    self.adapt_r, self.adapt_coast = adapt_r, adapt_coast
    self.coverage = coverage
    if c_max is None and coverage is not None:
      c_max = int(coverage.max())
    self.c_max = None if c_max is None else max(int(c_max), 1)
    self.tracks = []
    self.next_id = 1

  def set_coverage(self, coverage):
    # Swap the coverage map (e.g. after a camera failure); c_max stays at its nominal value.
    self.coverage = coverage

  def coverage_scale(self, pos_m):
    if self.coverage is None:
      return 1.0
    return self.c_max / max(int(self.coverage[metres_to_cell(pos_m)]), 1)

  def scale(self, pos_m):
    # Measurement-noise scale (adaptive R).
    return self.coverage_scale(pos_m) if self.adapt_r else 1.0

  def miss_budget(self, pos_m):
    if self.coverage is None or not self.adapt_coast:
      return self.max_misses
    return int(round(self.max_misses * min(self.coverage_scale(pos_m), MAX_MISS_SCALE)))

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


def run_tracker(dets_by_frame, frames, params, coverage=None, adapt_r=True, adapt_coast=True,
                coverage_by_frame=None, c_max=None):
  """Track over consecutive `frames`. Returns (n, 4) rows: frame, track_id, x_m, y_m.
  coverage: one map for the whole sequence; coverage_by_frame: {frame: map} for changing camera sets
  (c_max then defaults to the first frame's map)."""
  if coverage_by_frame is not None and coverage is None:
    coverage = coverage_by_frame[frames[0]]
  tracker = Tracker(params['gate_m'], params['n_init'], params['max_misses'],
                    params.get('meas_std_m', DEFAULTS['meas_std_m']), params.get('accel_std', DEFAULTS['accel_std']),
                    coverage, adapt_r, adapt_coast, c_max)
  rows = []
  for frame in frames:
    if coverage_by_frame is not None:
      tracker.set_coverage(coverage_by_frame[frame])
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


# ---------------------------------------------------------------------------------------------------
# Experiments used by analysis.ipynb (cached detections only; see infer.py for the layout).

TRACK_CONFIGS = {
  'plain': None,
  'adaptive R': (True, False),
  'adaptive coasting': (False, True),
  'visibility-aware': (True, True),
}
_coverage_cache = {}


def cached_coverage(cams):
  cams = tuple(sorted(cams))
  if cams not in _coverage_cache:
    _coverage_cache[cams] = coverage_map(cams)
  return _coverage_cache[cams]


def tracker_params():
  if os.path.exists(PARAMS_PATH):
    with open(PARAMS_PATH) as f:
      return json.load(f)
  return dict(DEFAULTS)


def evaluate_subset(method, cams, gt=None, thr_m=1.0):
  """Detection (MODA, MODP, precision, recall) and plain-tracker (IDF1, MOTA, IDsw) metrics for one
  method and camera subset on the 40 test frames, or None if the detections do not exist."""
  import baseline
  import infer
  path = infer.ensure_dets(method, cams)
  if path is None:
    return None
  recall, precision, moda, modp = baseline.score(path, TEST_FRAMES)
  gt = load_gt(TEST_FRAMES) if gt is None else gt
  hyp = run_tracker(infer.load_dets_m(path), TEST_FRAMES, tracker_params())
  m = evaluate(hyp, gt, TEST_FRAMES, thr_m)
  return {'method': method, 'cams': infer.subset_tag(cams), 'n_cams': len(cams), 'MODA': moda, 'MODP': modp,
          'precision': precision, 'recall': recall, 'IDF1': m['IDF1'], 'MOTA': m['MOTA'], 'IDsw': m['IDsw']}


def main_table(methods):
  """One row per method with all-camera detections."""
  import infer
  gt = load_gt(TEST_FRAMES)
  rows = [evaluate_subset(m, infer.ALL_CAMS, gt) for m in methods]
  return [r for r in rows if r is not None]


def robustness(methods):
  """evaluate_subset for every available robustness subset, n = 7..1. Returns (rows, summary) where
  summary has mean and std over subsets per (method, n)."""
  import infer
  gt = load_gt(TEST_FRAMES)
  rows = []
  for method in methods:
    have = set(infer.available_subsets(method))
    for n in range(infer.NUM_CAM, 0, -1):
      for cams in infer.robustness_subsets(n):
        if cams in have:
          rows.append(evaluate_subset(method, cams, gt))
  summary = []
  for method in methods:
    for n in range(infer.NUM_CAM, 0, -1):
      sel = [r for r in rows if r['method'] == method and r['n_cams'] == n]
      if not sel:
        continue
      entry = {'method': method, 'n_cams': n, 'n_subsets': len(sel)}
      for k in ('MODA', 'IDF1'):
        vals = np.array([r[k] for r in sel])
        entry[f'{k}_mean'], entry[f'{k}_std'] = float(vals.mean()), float(vals.std())
      summary.append(entry)
  return rows, summary


def dynamic_run(method, seed, config, gt=None, thr_m=1.0):
  """Track one failure schedule with one tracker config. Returns (metrics dict, hyp rows, failures) or
  None if the method lacks detections for a camera set in the schedule."""
  import infer
  failures, active = infer.failure_schedule(seed)
  dets, missing = infer.dynamic_dets(method, active)
  if missing:
    return None
  gt = load_gt(TEST_FRAMES) if gt is None else gt
  flags = TRACK_CONFIGS[config]
  if flags is None:
    hyp = run_tracker(dets, TEST_FRAMES, tracker_params())
  else:
    cov = {f: cached_coverage(active[f]) for f in TEST_FRAMES}
    hyp = run_tracker(dets, TEST_FRAMES, tracker_params(), adapt_r=flags[0], adapt_coast=flags[1],
                      coverage_by_frame=cov)
  return evaluate(hyp, gt, TEST_FRAMES, thr_m), hyp, failures


def dynamic_failure(methods, configs=('plain', 'visibility-aware'), seeds=None):
  """IDF1/MOTA/IDsw per (method, config, seed) under the dynamic-failure schedules, and a summary with
  mean and std over seeds."""
  import infer
  seeds = infer.FAIL_SEEDS if seeds is None else seeds
  gt = load_gt(TEST_FRAMES)
  rows = []
  for method in methods:
    for config in configs:
      for seed in seeds:
        out = dynamic_run(method, seed, config, gt)
        if out is not None:
          m = out[0]
          rows.append({'method': method, 'config': config, 'seed': seed, 'IDF1': m['IDF1'], 'MOTA': m['MOTA'],
                       'IDsw': m['IDsw']})
  summary = []
  for method in methods:
    for config in configs:
      sel = [r for r in rows if r['method'] == method and r['config'] == config]
      if not sel:
        continue
      entry = {'method': method, 'config': config, 'n_seeds': len(sel)}
      for k in ('IDF1', 'MOTA', 'IDsw'):
        vals = np.array([r[k] for r in sel], dtype=float)
        entry[f'{k}_mean'], entry[f'{k}_std'] = float(vals.mean()), float(vals.std())
      summary.append(entry)
  return rows, summary


def windowed_idf1(hyp, gt, frames, window=8, thr_m=1.0):
  """IDF1 over a trailing window of `window` frames, for each frame from the window-th on."""
  out = []
  for i in range(window - 1, len(frames)):
    win = frames[i - window + 1:i + 1]
    h = hyp[np.isin(hyp[:, 0], win)]
    g = gt[np.isin(gt[:, 0], win)]
    out.append((frames[i], evaluate(h, g, win, thr_m)['IDF1']))
  return np.array(out)


def dynamic_timeline(method, seed, configs=('plain', 'visibility-aware'), window=8):
  """Windowed IDF1 over time for one schedule: {'failures': [(frame, cam)], config: (n, 2) array}."""
  gt = load_gt(TEST_FRAMES)
  out = {}
  for config in configs:
    res = dynamic_run(method, seed, config, gt)
    if res is None:
      return None
    out[config] = windowed_idf1(res[1], gt, TEST_FRAMES, window)
    out['failures'] = res[2]
  return out


def track_rows(method, cams=None):
  """Plain-tracker output (frame, id, x_m, y_m) for a method on a camera subset (default all)."""
  import infer
  path = infer.ensure_dets(method, infer.ALL_CAMS if cams is None else cams)
  return None if path is None else run_tracker(infer.load_dets_m(path), TEST_FRAMES, tracker_params())


def save_csv(rows, path):
  os.makedirs(os.path.dirname(path), exist_ok=True)
  with open(path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    for r in rows:
      writer.writerow({k: (f'{v:.2f}' if isinstance(v, float) else v) for k, v in r.items()})


def latex_booktabs(rows, columns, path, caption, label, lower_better=('IDsw',)):
  """Write a booktabs table (sn-jnl). columns: [(key, header, fmt)]; the best value per numeric column is
  bold (highest, or lowest for keys in lower_better)."""
  best = {}
  for key, _, fmt in columns:
    if fmt is None:
      continue
    vals = [r[key] for r in rows]
    best[key] = min(vals) if key in lower_better else max(vals)
  lines = ['\\begin{table}[h]', '\\centering', f'\\caption{{{caption}}}\\label{{{label}}}',
           '\\begin{tabular}{l' + 'r' * (len(columns) - 1) + '}', '\\toprule',
           ' & '.join(h for _, h, _ in columns) + ' \\\\', '\\midrule']
  for r in rows:
    cells = []
    for key, _, fmt in columns:
      if fmt is None:
        cells.append(str(r[key]).replace('_', '\\_'))
        continue
      text = format(r[key], fmt)
      cells.append(f'\\textbf{{{text}}}' if len(rows) > 1 and r[key] == best[key] else text)
    lines.append(' & '.join(cells) + ' \\\\')
  lines += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
  os.makedirs(os.path.dirname(path), exist_ok=True)
  with open(path, 'w') as f:
    f.write('\n'.join(lines) + '\n')
  return '\n'.join(lines)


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
