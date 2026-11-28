"""Late-fusion baseline: per-view YOLO person boxes -> feet on the ground plane -> greedy fusion.

  uv run python baseline.py --tune             # grid-search conf and radius on 40 train frames
  uv run python baseline.py                    # score the 40 test frames with the tuned values
  uv run python baseline.py --cams 1,3,5       # same, using only cameras C1, C3, C5 (1-based)
  uv run python baseline.py --detect-frames 400:600 1200:1400   # only run and cache YOLO for these frames

Runs on CPU. Raw YOLO boxes are cached per frame and camera in outputs/detections/late_fusion/raw/,
so detection runs only once per frame. Detections are written in MVDet's res format (frame, grid_x,
grid_y) and scored with the Python MODA evaluation.
"""
import argparse
import csv
import json
import os
import time

import numpy as np

import geometry
from multiview_detector.evaluation.pyeval.evaluateDetection import evaluateDetection_py

REPO = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = geometry.DATA_ROOT
GT_FPATH = os.path.join(DATA_ROOT, 'gt.txt')
OUT_DIR = os.path.join(REPO, 'outputs')
DET_DIR = os.path.join(OUT_DIR, 'detections', 'late_fusion')
RAW_DIR = os.path.join(DET_DIR, 'raw')
RESULTS_DIR = os.path.join(OUT_DIR, 'results')
PARAMS_PATH = os.path.join(RESULTS_DIR, 'late_fusion_params.json')
WEIGHTS = os.path.join(OUT_DIR, 'weights', 'yolo', 'yolo26m.pt')
NUM_CAM = 7
# Wildtrack worldgrid is 480 x 1440 (grid_x, grid_y), 2.5 cm per cell.
GRID_SHAPE = (480, 1440)
# Boxes are cached down to this confidence so the threshold can be tuned without re-running YOLO.
CONF_FLOOR = 0.05
PERSON_CLASS = 0
# MVDet's split: first 90% of the 400 annotated frames (0, 5, ..., 1795) train, the rest test.
# Annotated frames are 5 frame indices apart.
FRAME_STEP = 5
TRAIN_FRAMES = list(range(0, 1800, FRAME_STEP))
TEST_FRAMES = list(range(1800, 2000, 5))
# ~40 train frames for tuning, spread over the whole train sequence.
TUNE_FRAMES = TRAIN_FRAMES[::9]
TUNE_CONFS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9]
TUNE_RADII_CM = [25, 50, 75, 100, 125, 150, 200]


def raw_path(frame, cam):
  return os.path.join(RAW_DIR, f'{frame:04d}_C{cam + 1}.npy')


def load_yolo(threads):
  # Keep ultralytics' settings file inside the repo and turn its analytics sync off.
  os.environ.setdefault('YOLO_CONFIG_DIR', os.path.join(REPO, '.tmp', 'ultralytics_cfg'))
  import torch
  from ultralytics import YOLO
  from ultralytics.utils import SETTINGS
  SETTINGS.update({'sync': False})
  torch.set_num_threads(threads)
  os.makedirs(os.path.dirname(WEIGHTS), exist_ok=True)
  return YOLO(WEIGHTS)


def detect(frames, imgsz=1280, threads=6):
  """Run YOLO on every (frame, camera) not yet cached. Cache: (n, 5) float32 x1, y1, x2, y2, conf
  in original 1920x1080 pixels, person class only, conf >= CONF_FLOOR. Returns seconds per image."""
  os.makedirs(RAW_DIR, exist_ok=True)
  meta = {'weights': os.path.basename(WEIGHTS), 'imgsz': imgsz, 'conf_floor': CONF_FLOOR}
  meta_path = os.path.join(RAW_DIR, 'meta.json')
  if os.path.exists(meta_path):
    with open(meta_path) as f:
      cached = json.load(f)
    if cached != meta:
      raise RuntimeError(f'raw cache was made with {cached}, not {meta}; clear {RAW_DIR} to redo it')
  todo = [f for f in frames if not all(os.path.exists(raw_path(f, c)) for c in range(NUM_CAM))]
  if not todo:
    return None
  fpaths = geometry.get_base(DATA_ROOT).get_image_fpaths(set(todo))
  model = load_yolo(threads)
  t0 = time.time()
  for i, frame in enumerate(todo):
    paths = [fpaths[cam][frame] for cam in range(NUM_CAM)]
    results = model.predict(paths, imgsz=imgsz, conf=CONF_FLOOR, classes=[PERSON_CLASS], device='cpu',
                            verbose=False)
    for cam, res in enumerate(results):
      boxes = res.boxes
      arr = np.hstack([boxes.xyxy.numpy(), boxes.conf.numpy()[:, None]]).astype(np.float32)
      np.save(raw_path(frame, cam), arr)
    elapsed = time.time() - t0
    print(f'  detect frame {frame} ({i + 1}/{len(todo)}), {elapsed / ((i + 1) * NUM_CAM):.2f} s/image')
  with open(meta_path, 'w') as f:
    json.dump(meta, f)
  return (time.time() - t0) / (len(todo) * NUM_CAM)


def ground_points(frame, cams, conf_thres):
  """Feet (bottom-centre of each box) of all cameras -> world ground points in cm.
  Returns (k, 2) world xy and (k,) conf, dropping points outside the BEV grid."""
  pts, confs = [], []
  for cam in cams:
    boxes = np.load(raw_path(frame, cam))
    boxes = boxes[boxes[:, 4] >= conf_thres]
    if len(boxes) == 0:
      continue
    feet = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])
    world = geometry.pixel_to_world(feet, cam)
    grid = geometry.world_to_grid(world)
    inside = (grid[0] >= 0) & (grid[0] < GRID_SHAPE[0]) & (grid[1] >= 0) & (grid[1] < GRID_SHAPE[1])
    pts.append(world[:, inside].T)
    confs.append(boxes[inside, 4])
  if not pts:
    return np.zeros((0, 2)), np.zeros(0)
  return np.concatenate(pts), np.concatenate(confs)


def fuse(points, confs, radius_cm):
  """Greedy fusion: take the most confident unassigned point, merge every unassigned point within
  radius_cm of it into one detection at their mean position. Single-view detections are kept."""
  order = np.argsort(-confs)
  assigned = np.zeros(len(points), dtype=bool)
  fused = []
  for i in order:
    if assigned[i]:
      continue
    members = (~assigned) & (np.linalg.norm(points - points[i], axis=1) < radius_cm)
    assigned |= members
    fused.append(points[members].mean(axis=0))
  return np.array(fused).reshape(-1, 2)


def fused_rows(frames, cams, conf_thres, radius_cm):
  """Fused detections for all frames as (n, 3) rows frame, grid_x, grid_y (rounded grid units)."""
  rows = []
  for frame in frames:
    pts, confs = ground_points(frame, cams, conf_thres)
    fused = fuse(pts, confs, radius_cm)
    if len(fused):
      grid = np.round(geometry.world_to_grid(fused.T)).T
      rows.append(np.hstack([np.full((len(grid), 1), frame), grid]))
  return np.concatenate(rows) if rows else np.zeros((0, 3))


def run_frames(frames, cams, conf_thres, radius_cm, res_fpath):
  """Write fused detections in MVDet's res format: one 'frame grid_x grid_y' row (%d) per detection."""
  rows = fused_rows(frames, cams, conf_thres, radius_cm)
  os.makedirs(os.path.dirname(res_fpath), exist_ok=True)
  np.savetxt(res_fpath, rows, '%d')
  return len(rows)


def score(res_fpath, frames):
  """(recall, precision, MODA, MODP) in percent, every frame in `frames` evaluated."""
  return evaluateDetection_py(os.path.abspath(res_fpath), GT_FPATH, 'Wildtrack', frames=frames)


def cams_tag(cams):
  return 'C' + ''.join(str(c + 1) for c in cams)


def tune(cams):
  """Grid search conf x radius on TUNE_FRAMES (train split); keep the best MODA."""
  csv_path = os.path.join(RESULTS_DIR, f'late_fusion_tune_{cams_tag(cams)}.csv')
  res_fpath = os.path.join(DET_DIR, 'tune', f'{cams_tag(cams)}.txt')
  best = None
  with open(csv_path, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['conf', 'radius_cm', 'MODA', 'MODP', 'precision', 'recall'])
    for conf in TUNE_CONFS:
      for radius in TUNE_RADII_CM:
        run_frames(TUNE_FRAMES, cams, conf, radius, res_fpath)
        recall, precision, moda, modp = score(res_fpath, TUNE_FRAMES)
        writer.writerow([conf, radius, f'{moda:.2f}', f'{modp:.2f}', f'{precision:.2f}', f'{recall:.2f}'])
        if best is None or moda > best['MODA']:
          best = {'conf': conf, 'radius_cm': radius, 'MODA': moda, 'MODP': modp, 'precision': precision,
                  'recall': recall}
  print(f'tuning grid -> {csv_path}')
  return best


def parse_frame_range(spec):
  """'START:END' -> annotated frames START, START+5, ... < END (END exclusive, like range())."""
  start, end = (int(v) for v in spec.split(':'))
  if start % FRAME_STEP or start < 0 or end <= start:
    raise argparse.ArgumentTypeError(f'{spec}: need 0 <= START < END with START a multiple of {FRAME_STEP}')
  return list(range(start, end, FRAME_STEP))


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--detect-frames', nargs='+', type=parse_frame_range, metavar='START:END',
                      help='only run and cache YOLO for annotated frames in [START, END) (step 5), then exit')
  parser.add_argument('--cams', default='1,2,3,4,5,6,7', help='1-based camera ids, e.g. 1,3,5')
  parser.add_argument('--tune', action='store_true', help='grid-search conf and radius on 40 train frames')
  parser.add_argument('--conf', type=float, help='override the tuned confidence threshold')
  parser.add_argument('--radius', type=float, help='override the tuned fusion radius (cm)')
  parser.add_argument('--imgsz', type=int, default=1280, help='YOLO inference size (long side)')
  parser.add_argument('--threads', type=int, default=6, help='CPU threads for YOLO')
  args = parser.parse_args()
  cams = sorted(int(c) - 1 for c in args.cams.split(','))
  assert all(0 <= c < NUM_CAM for c in cams), f'--cams must be in 1..{NUM_CAM}'
  os.makedirs(RESULTS_DIR, exist_ok=True)

  if args.detect_frames:
    frames = sorted({f for r in args.detect_frames for f in r})
    s_per_img = detect(frames, args.imgsz, args.threads)
    print(f'{len(frames)} frames ({frames[0]}..{frames[-1]}): '
          + ('already cached' if s_per_img is None else f'YOLO {s_per_img:.2f} s/image on CPU'))
    return

  frames = TUNE_FRAMES if args.tune else TEST_FRAMES
  s_per_img = detect(frames, args.imgsz, args.threads)
  if s_per_img is not None:
    print(f'YOLO: {s_per_img:.2f} s/image on CPU ({args.threads} threads, imgsz {args.imgsz})')

  t0 = time.time()
  if args.tune:
    best = tune(cams)
    best['cams'] = cams_tag(cams)
    with open(PARAMS_PATH, 'w') as f:
      json.dump(best, f, indent=2)
    print(f'chosen on train frames: conf {best["conf"]}, radius {best["radius_cm"]} cm  (train MODA '
          f'{best["MODA"]:.1f}, MODP {best["MODP"]:.1f}, prec {best["precision"]:.1f}, recall {best["recall"]:.1f})'
          f' -> {PARAMS_PATH}')
  else:
    with open(PARAMS_PATH) as f:
      params = json.load(f)
    conf = params['conf'] if args.conf is None else args.conf
    radius = params['radius_cm'] if args.radius is None else args.radius
    # Same layout as infer.py's outputs: outputs/detections/<method>/<subset>/test.txt.
    res_fpath = os.path.join(DET_DIR, cams_tag(cams), 'test.txt')
    n = run_frames(TEST_FRAMES, cams, conf, radius, res_fpath)
    recall, precision, moda, modp = score(res_fpath, TEST_FRAMES)
    print(f'test {cams_tag(cams)} (conf {conf}, radius {radius} cm, {n} detections): MODA {moda:.1f}  '
          f'MODP {modp:.1f}  precision {precision:.1f}  recall {recall:.1f}')
    csv_path = os.path.join(RESULTS_DIR, 'late_fusion_test.csv')
    new_file = not os.path.exists(csv_path)
    with open(csv_path, 'a', newline='') as f:
      writer = csv.writer(f)
      if new_file:
        writer.writerow(['cams', 'conf', 'radius_cm', 'MODA', 'MODP', 'precision', 'recall'])
      writer.writerow([cams_tag(cams), conf, radius, f'{moda:.2f}', f'{modp:.2f}', f'{precision:.2f}',
                       f'{recall:.2f}'])
  print(f'fuse + eval: {time.time() - t0:.1f} s')


if __name__ == '__main__':
  main()
