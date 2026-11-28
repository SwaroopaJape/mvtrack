"""Detection outputs shared by inference, analysis and the UI.

Layout (the contract inference must write and analysis reads):
  outputs/detections/<method>/<subset>/test.txt       MVDet res format: 'frame grid_x grid_y' (%d), after NMS,
                                                      all 40 test frames, full-resolution grid units
  outputs/detections/<method>/<subset>/heatmaps.npz   optional: 'frames' (F,), 'maps' (F, 120, 360) BEV scores

<method> is 'late_fusion' or a training run name (run_a, run_b, ...). <subset> is the camera tag, e.g.
C1234567 or C135 (1-based ids, ascending). required_subsets() lists every subset the analysis asks for:
the static-robustness subsets plus every camera set that occurs in the dynamic-failure schedules.

Late-fusion detections are computed on demand from the cached YOLO boxes (baseline.py). Model inference
for training runs is not implemented here yet.
"""
import itertools
import os

import numpy as np

import baseline
import geometry

REPO = os.path.dirname(os.path.abspath(__file__))
DET_ROOT = os.path.join(REPO, 'outputs', 'detections')
RESULTS_DIR = os.path.join(REPO, 'outputs', 'results')
NUM_CAM = 7
ALL_CAMS = tuple(range(NUM_CAM))
TEST_FRAMES = baseline.TEST_FRAMES
MAP_SHAPE = (120, 360)
GRID_REDUCE = 4
# Static robustness: at most this many subsets per size, sampled with a fixed seed.
MAX_SUBSETS = 10
SUBSET_SEED = 0
# Dynamic failure: cameras go offline one at a time, permanently, at random test frames.
N_FAILURES = 3
FAIL_SEEDS = tuple(range(10))


def subset_tag(cams):
  """0-based camera ids -> 'C135' style tag (1-based, ascending)."""
  return 'C' + ''.join(str(c + 1) for c in sorted(cams))


def parse_tag(tag):
  return tuple(int(ch) - 1 for ch in tag[1:])


def det_path(method, cams):
  return os.path.join(DET_ROOT, method, subset_tag(cams), 'test.txt')


def robustness_subsets(n, k=MAX_SUBSETS, seed=SUBSET_SEED):
  """All camera subsets of size n, or k of them sampled without replacement if there are more than k."""
  combos = list(itertools.combinations(ALL_CAMS, n))
  if len(combos) <= k:
    return combos
  idx = np.random.default_rng(seed + n).choice(len(combos), size=k, replace=False)
  return [combos[i] for i in sorted(idx)]


def failure_schedule(seed, n_fail=N_FAILURES, frames=TEST_FRAMES):
  """Random camera failures on the test sequence. Returns (failures, active_by_frame):
  failures = [(frame, cam)] in time order; active_by_frame = {frame: tuple of active cams}.
  Failures happen at distinct frames in the middle 70% of the sequence, each removing one random active
  camera for the rest of the sequence."""
  rng = np.random.default_rng(1000 + seed)
  lo, hi = int(len(frames) * 0.15), int(len(frames) * 0.85)
  fail_idx = sorted(rng.choice(np.arange(lo, hi), size=n_fail, replace=False))
  active = list(ALL_CAMS)
  failures = []
  for i in fail_idx:
    cam = int(rng.choice(active))
    active.remove(cam)
    failures.append((frames[i], cam))
  active_by_frame = {}
  current = set(ALL_CAMS)
  pending = list(failures)
  for frame in frames:
    while pending and pending[0][0] <= frame:
      current.discard(pending.pop(0)[1])
    active_by_frame[frame] = tuple(sorted(current))
  return failures, active_by_frame


def required_subsets():
  """Every camera subset the analysis reads: robustness subsets for n = 7..1 and every active set in
  the dynamic-failure schedules. Inference should write detections for all of them."""
  subsets = set()
  for n in range(NUM_CAM, 0, -1):
    subsets.update(robustness_subsets(n))
  for seed in FAIL_SEEDS:
    subsets.update(failure_schedule(seed)[1].values())
  return sorted(subsets, key=lambda s: (-len(s), s))


def list_methods():
  """'late_fusion' first, then every other folder in outputs/detections/ (training runs), sorted."""
  runs = sorted(d for d in os.listdir(DET_ROOT) if os.path.isdir(os.path.join(DET_ROOT, d))
                and d not in ('late_fusion',)) if os.path.isdir(DET_ROOT) else []
  return ['late_fusion'] + runs


def available_subsets(method):
  """Camera subsets (0-based tuples) that have a test.txt for this method."""
  if method == 'late_fusion':
    return required_subsets()
  folder = os.path.join(DET_ROOT, method)
  if not os.path.isdir(folder):
    return []
  return [parse_tag(t) for t in sorted(os.listdir(folder))
          if t.startswith('C') and os.path.exists(os.path.join(folder, t, 'test.txt'))]


def ensure_dets(method, cams):
  """Path to the method's test.txt for this camera subset, or None if it does not exist.
  Late fusion is fused from the cached YOLO boxes on first use, with the train-tuned parameters."""
  path = det_path(method, cams)
  if os.path.exists(path):
    return path
  if method != 'late_fusion':
    return None
  params = baseline_params()
  baseline.run_frames(TEST_FRAMES, sorted(cams), params['conf'], params['radius_cm'], path)
  return path


def baseline_params():
  import json
  with open(baseline.PARAMS_PATH) as f:
    return json.load(f)


def load_dets_m(path):
  """MVDet res file -> {frame: (k, 2) ground positions in metres}."""
  res = np.loadtxt(path, ndmin=2)
  out = {f: np.zeros((0, 2)) for f in TEST_FRAMES}
  for frame in np.unique(res[:, 0]) if res.size else []:
    grid = res[res[:, 0] == frame, 1:3].T
    out[int(frame)] = (geometry.grid_to_world(grid) / 100).T
  return out


def dynamic_dets(method, active_by_frame):
  """Detections under a failure schedule: frame f uses the method's detections for the cameras active
  at f. Returns ({frame: (k, 2) metres}, missing subsets)."""
  out, missing, cache = {}, [], {}
  for frame, cams in active_by_frame.items():
    if cams not in cache:
      path = ensure_dets(method, cams)
      cache[cams] = load_dets_m(path) if path else None
      if path is None:
        missing.append(cams)
    if cache[cams] is not None:
      out[frame] = cache[cams][frame]
  return out, missing


def bev_heatmap(method, frame, cams=ALL_CAMS):
  """(120, 360) BEV score map for one test frame and a label saying what it is, or (None, reason).
  Preference: heatmaps.npz from inference > the trainer's last test dump outputs/results/<run>/all_res.txt
  (scores >= cls_thres only) > for late fusion, a Gaussian splat (sigma 20 cm) of the projected feet."""
  npz = os.path.join(DET_ROOT, method, subset_tag(cams), 'heatmaps.npz')
  if os.path.exists(npz):
    data = np.load(npz)
    hit = np.where(data['frames'] == frame)[0]
    if len(hit):
      return data['maps'][hit[0]], f'{method}: BEV heatmap'
  dump = os.path.join(RESULTS_DIR, method, 'all_res.txt')
  if method != 'late_fusion' and os.path.exists(dump) and tuple(cams) == ALL_CAMS:
    res = np.loadtxt(dump, ndmin=2)
    res = res[res[:, 0] == frame]
    heat = np.zeros(MAP_SHAPE)
    heat[(res[:, 1] // GRID_REDUCE).astype(int), (res[:, 2] // GRID_REDUCE).astype(int)] = res[:, 3]
    return heat, f'{method}: BEV scores >= 0.4 (last test epoch)'
  if method == 'late_fusion':
    params = baseline_params()
    pts, _ = baseline.ground_points(frame, sorted(cams), params['conf'])
    cells = geometry.world_to_grid(pts.T) / GRID_REDUCE if len(pts) else np.zeros((2, 0))
    rows, cols = np.mgrid[0:MAP_SHAPE[0], 0:MAP_SHAPE[1]]
    heat = np.zeros(MAP_SHAPE)
    for r, c in cells.T:
      heat += np.exp(-((rows - r) ** 2 + (cols - c) ** 2) / (2 * 2.0 ** 2))
    return heat, f'late fusion: projected per-view feet, conf >= {params["conf"]}'
  return None, f'{method}: no heatmap for frame {frame}'


def gt_grid(frame):
  """GT positions for a frame from gt.txt, full-resolution grid units (n, 2)."""
  gt = np.loadtxt(baseline.GT_FPATH, ndmin=2)
  return gt[gt[:, 0] == frame, 1:3]
