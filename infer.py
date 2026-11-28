"""Detection outputs shared by inference, analysis and the UI.

Layout (the contract inference must write and analysis reads):
  outputs/detections/<method>/<subset>/test.txt       MVDet res format: 'frame grid_x grid_y' (%d), after NMS,
                                                      all 40 test frames, full-resolution grid units
  outputs/detections/<method>/<subset>/heatmaps.npz   optional: 'frames' (F,), 'maps' (F, 120, 360) BEV scores

<method> is 'late_fusion' or a training run name (run_a, run_b, ...). <subset> is the camera tag, e.g.
C1234567 or C135 (1-based ids, ascending). required_subsets() lists every subset the analysis asks for:
the static-robustness subsets plus every camera set that occurs in the dynamic-failure schedules.

Late-fusion detections are computed on demand from the cached YOLO boxes (baseline.py).

Model inference for a training run (GPU):
  uv run python infer.py --run run_a            # all 127 camera subsets + validation against the run's CSV
  uv run python infer.py --run run_a --subsets C1234567 --bf16
Each test frame's 7 views are warped to BEV once; each subset then zeroes the dropped views and runs only
the BEV head. Peaks and NMS follow MVDet's PerspectiveTrainer.test().
"""
import argparse
import csv
import itertools
import os
import time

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


def late_fusion_dets(active_by_frame):
  """Late fusion for any frames and per-frame camera sets, from the cached YOLO boxes (no files written):
  {frame: (k, 2) metres}. Same rounding to grid units as the test.txt route."""
  params = baseline_params()
  out = {}
  for frame, cams in active_by_frame.items():
    rows = baseline.fused_rows([frame], sorted(cams), params['conf'], params['radius_cm'])
    out[frame] = (geometry.grid_to_world(rows[:, 1:3].T) / 100).T if len(rows) else np.zeros((0, 2))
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


ALL_SUBSETS = [c for n in range(NUM_CAM, 0, -1) for c in itertools.combinations(ALL_CAMS, n)]
# MVDet test() settings: occupancy threshold, NMS radius in grid units (50 cm), grid_reduce.
CLS_THRES = 0.4
NMS_DIST = 20
CHECKPOINT_DIR = os.path.join(REPO, 'outputs', 'checkpoints')


def load_model(run, epoch=10, device='cuda:0'):
  """PerspTransDetector with outputs/checkpoints/<run>/epoch_XX.pth, in eval mode, plus the test set."""
  import torch
  import train
  base = train.Wildtrack(train.DATA_ROOT)
  test_set = train.frameDataset(base, train=False, transform=train.build_transform(), grid_reduce=4, img_reduce=4,
                                force_download=False)
  model = train.PerspTransDetector(test_set, 'resnet18', device=device)
  state = torch.load(os.path.join(CHECKPOINT_DIR, run, f'epoch_{epoch:02d}.pth'), map_location=device)
  model.load_state_dict(state)
  model.eval()
  return model, test_set


def peaks_nms(map_res, frame, cls_thres=CLS_THRES, grid_reduce=GRID_REDUCE):
  """One frame's (120, 360) fp32 CPU map -> (k, 3) rows frame, grid_x, grid_y, exactly as MVDet's test():
  every cell above cls_thres is a candidate (ij indexing, scaled by grid_reduce), then per-frame NMS with
  radius 20 grid units and no top-k limit."""
  import torch
  from multiview_detector.utils.nms import nms
  scores = map_res[map_res > cls_thres]
  if len(scores) == 0:
    return torch.zeros((0, 3))
  positions = (map_res > cls_thres).nonzero().float() * grid_reduce
  ids, count = nms(positions, scores, NMS_DIST, np.inf)
  return torch.cat([torch.ones([count, 1]) * frame, positions[ids[:count], :]], dim=1)


def run_inference(run, subsets=ALL_SUBSETS, amp=False, epoch=10, device='cuda:0', num_workers=4):
  """Write outputs/detections/<run>/<subset>/test.txt for every subset, and heatmaps.npz for the all-camera
  subset. Default fp32, like the trainer's test(), whose MODA it reproduces; amp=True uses bf16 autocast for
  the backbone and BEV head (the warp is always fp32). Returns seconds spent per stage."""
  import torch
  # Deterministic convolution algorithms, so repeated inference gives identical detections.
  torch.backends.cudnn.benchmark = False
  torch.backends.cudnn.deterministic = True
  t0 = time.time()
  model, test_set = load_model(run, epoch, device)
  loader = torch.utils.data.DataLoader(test_set, batch_size=1, shuffle=False, num_workers=num_workers,
                                       pin_memory=True)
  t_load = time.time() - t0
  rows = {cams: [] for cams in subsets}
  heat_frames, heat_maps = [], []
  t_views = t_heads = 0.0
  with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
    for data, _, _, frame in loader:
      frame = int(frame)
      torch.cuda.synchronize()
      t1 = time.time()
      feats = [model.precomputed_world_feature(data[:, cam], cam) for cam in range(NUM_CAM)]
      zeros = torch.zeros_like(feats[0])
      torch.cuda.synchronize()
      t2 = time.time()
      for cams in subsets:
        map_res = model.bev_head([feats[c] if c in cams else zeros for c in range(NUM_CAM)], 1)
        map_cpu = map_res.detach().float().cpu().squeeze()
        rows[cams].append(peaks_nms(map_cpu, frame))
        if cams == ALL_CAMS:
          heat_frames.append(frame)
          heat_maps.append(map_cpu.numpy().astype(np.float16))
      t_heads += time.time() - t2
      t_views += t2 - t1
  for cams, frame_rows in rows.items():
    path = det_path(run, cams)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out = torch.cat(frame_rows).numpy() if frame_rows else np.zeros((0, 3))
    np.savetxt(path, out, '%d')
  if heat_maps:
    np.savez_compressed(os.path.join(DET_ROOT, run, subset_tag(ALL_CAMS), 'heatmaps.npz'),
                        frames=np.array(heat_frames), maps=np.stack(heat_maps))
  return {'load_s': t_load, 'views_s': t_views, 'heads_s': t_heads, 'total_s': time.time() - t0,
          'n_subsets': len(subsets)}


def csv_moda(run):
  """MODA of the last row of outputs/results/<run>_log.csv (the trainer's final test)."""
  with open(os.path.join(RESULTS_DIR, f'{run}_log.csv')) as f:
    return float(list(csv.DictReader(f))[-1]['MODA'])


def validate(run, tol=0.15):
  """Score the all-camera subset with the fixed evaluation and compare with the run's last CSV row."""
  recall, precision, moda, modp = baseline.score(det_path(run, ALL_CAMS), TEST_FRAMES)
  ref = csv_moda(run)
  return {'run': run, 'MODA': moda, 'MODP': modp, 'precision': precision, 'recall': recall, 'csv_MODA': ref,
          'diff': moda - ref, 'ok': abs(moda - ref) <= tol}


def gt_grid(frame):
  """GT positions for a frame from gt.txt, full-resolution grid units (n, 2)."""
  gt = np.loadtxt(baseline.GT_FPATH, ndmin=2)
  return gt[gt[:, 0] == frame, 1:3]


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--run', required=True, help='training run name (outputs/checkpoints/<run>/)')
  parser.add_argument('--epoch', type=int, default=10)
  parser.add_argument('--subsets', default='all', help="'all' (127 subsets) or tags like C1234567,C135")
  parser.add_argument('--bf16', action='store_true', help='bf16 autocast (default fp32, like the trainer test())')
  parser.add_argument('--device', default='cuda:0')
  args = parser.parse_args()
  subsets = ALL_SUBSETS if args.subsets == 'all' else [parse_tag(t) for t in args.subsets.split(',')]
  if ALL_CAMS not in subsets:
    subsets = [ALL_CAMS] + subsets
  t = run_inference(args.run, subsets, amp=args.bf16, epoch=args.epoch, device=args.device)
  print(f'{args.run}: {t["n_subsets"]} subsets, {"bf16" if args.bf16 else "fp32"}: total {t["total_s"]:.1f} s '
        f'(model+data setup {t["load_s"]:.1f} s, 7-view warps {t["views_s"]:.1f} s, BEV heads + NMS '
        f'{t["heads_s"]:.1f} s)')
  v = validate(args.run)
  print(f'{args.run} all-7 MODA {v["MODA"]:.2f} (MODP {v["MODP"]:.2f}, P {v["precision"]:.2f}, R {v["recall"]:.2f}) '
        f'vs CSV {v["csv_MODA"]:.2f}: diff {v["diff"]:+.2f} -> {"OK" if v["ok"] else "MISMATCH"}')
  if not v['ok']:
    raise SystemExit(1)


if __name__ == '__main__':
  main()
