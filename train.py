"""Training entry point for MVDet on Wildtrack (single GPU).

  uv run python train.py --memtest            # 20-iteration memory/stability test
  uv run python train.py --smoke              # 1 epoch capped at 20 iters + full test eval
  uv run python train.py --run run_a          # MVDet's 10-epoch schedule
  uv run python train.py --run run_a --resume # continue from outputs/checkpoints/run_a/last.pth
  add --aug and/or --dropview to a training run for augmentation / DropView (train set only)
"""
import os
# Must be set before torch is imported so the CUDA caching allocator picks it up.
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import argparse  # noqa: E402
import csv  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torchvision.transforms as T  # noqa: E402

REPO = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(REPO, 'data', 'Wildtrack')
sys.path.insert(0, os.path.join(REPO, 'mvdet'))
from multiview_detector.datasets import Wildtrack, frameDataset  # noqa: E402
from multiview_detector.loss.gaussian_mse import GaussianMSE  # noqa: E402
from multiview_detector.models.persp_trans_detector import PerspTransDetector  # noqa: E402
from multiview_detector.evaluation.pyeval.evaluateDetection import evaluateDetection_py  # noqa: E402
from multiview_detector.utils.image_utils import img_color_denormalize  # noqa: E402
from multiview_detector.utils.meters import AverageMeter  # noqa: E402
import multiview_detector.trainer as mvdet_trainer  # noqa: E402

OUT_DIR = os.path.join(REPO, 'outputs')

# Input resolution used by MVDet's main.py (H, W).
IMG_SIZE = (720, 1280)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transform(img_size=IMG_SIZE, normalize=True):
  # normalize=False leaves images in [0, 1] for AugDataset, which normalizes after augmenting.
  steps = [T.Resize(list(img_size)), T.ToTensor()]
  if normalize:
    steps.append(T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
  return T.Compose(steps)


def compute_loss(criterion, dataset, map_res, imgs_res, map_gt, imgs_gt, alpha=1.0, view_mask=None):
  # Same loss as MVDet's PerspectiveTrainer.train: BEV loss + alpha * mean per-view loss.
  # Computed in fp32: outputs and targets are cast with .float(); call this outside autocast.
  if view_mask is not None:
    return compute_loss_dropview(criterion, dataset, map_res, imgs_res, map_gt, imgs_gt, alpha, view_mask)
  img_loss = 0
  for img_res, img_gt in zip(imgs_res, imgs_gt):
    img_loss += criterion(img_res.float(), img_gt.to(img_res.device).float(), dataset.img_kernel)
  map_loss = criterion(map_res.float(), map_gt.to(map_res.device).float(), dataset.map_kernel)
  return map_loss + img_loss / len(imgs_gt) * alpha


def compute_loss_dropview(criterion, dataset, map_res, imgs_res, map_gt, imgs_gt, alpha, view_mask):
  # DropView: dropped views add no image-head loss; the per-view loss is averaged over the kept
  # (view, sample) pairs. The BEV target keeps everyone, including people only the dropped views saw.
  view_mask = view_mask.to(map_res.device).bool()
  img_loss, n_kept = 0, 0
  for cam, (img_res, img_gt) in enumerate(zip(imgs_res, imgs_gt)):
    keep = view_mask[:, cam]
    k = int(keep.sum())
    if k == 0:
      continue
    img_gt = img_gt.to(map_res.device)
    img_loss += criterion(img_res[keep].float(), img_gt[keep].float(), dataset.img_kernel) * k
    n_kept += k
  map_loss = criterion(map_res.float(), map_gt.to(map_res.device).float(), dataset.map_kernel)
  return map_loss + img_loss / n_kept * alpha


GRAY_WEIGHTS = torch.tensor([0.299, 0.587, 0.114]).view(3, 1, 1)


def sample_view_mask(num_cam, p_drop=0.25):
  # Drop each view with probability p_drop, keeping at least one.
  keep = torch.rand(num_cam) >= p_drop
  if not keep.any():
    keep[torch.randint(num_cam, ())] = True
  return keep


def photometric(img, strength=0.2, p_blur=0.5):
  # img (3, H, W) in [0, 1]. Brightness, contrast and saturation factors each ~U(1-strength, 1+strength),
  # then with probability p_blur a 5-tap separable Gaussian blur with sigma ~U(0.3, 1.0).
  def factor():
    return 1 + (torch.rand(()).item() * 2 - 1) * strength
  img = img * factor()
  mean = (img * GRAY_WEIGHTS).sum(0).mean()
  img = (img - mean) * factor() + mean
  gray = (img * GRAY_WEIGHTS).sum(0, keepdim=True)
  img = gray + (img - gray) * factor()
  if torch.rand(()).item() < p_blur:
    sigma = 0.3 + torch.rand(()).item() * 0.7
    x = torch.arange(-2, 3, dtype=img.dtype)
    k = torch.exp(-x ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    out = F.conv2d(F.pad(img[None], (2, 2, 0, 0), mode='reflect'), k.view(1, 1, 1, 5).repeat(3, 1, 1, 1), groups=3)
    img = F.conv2d(F.pad(out, (0, 0, 2, 2), mode='reflect'), k.view(1, 1, 5, 1).repeat(3, 1, 1, 1), groups=3)[0]
  return img.clamp(0, 1)


def sample_crop_affine(full_hw, scale=(0.8, 1.0)):
  # Random resized crop that keeps the aspect ratio: area fraction s ~ U(scale), side factor f = sqrt(s),
  # top-left (x0, y0) uniform inside the image, resized back to full size.
  # Returns A (3, 3) float64 mapping original px (col, row, 1) -> augmented px.
  H, W = full_hw
  f = math.sqrt(scale[0] + torch.rand(()).item() * (scale[1] - scale[0]))
  x0 = torch.rand(()).item() * W * (1 - f)
  y0 = torch.rand(()).item() * H * (1 - f)
  return torch.tensor([[1 / f, 0, -x0 / f], [0, 1 / f, -y0 / f], [0, 0, 1]], dtype=torch.float64)


def warp_image_affine(img, A, full_hw):
  # Apply A (in original px) to a resized image tensor (3, h, w). Tensor px and original px are related by
  # MVDet's index scaling S = diag(W/w, H/h, 1), the same convention as the model's img_zoom_mat.
  h, w = img.shape[-2:]
  H, W = full_hw
  S = torch.diag(torch.tensor([W / w, H / h, 1.0], dtype=torch.float64))
  src_from_dst = torch.linalg.inv(torch.linalg.inv(S) @ A @ S)
  ys, xs = torch.meshgrid(torch.arange(h, dtype=torch.float64), torch.arange(w, dtype=torch.float64), indexing='ij')
  src = src_from_dst @ torch.stack([xs, ys, torch.ones_like(xs)]).reshape(3, -1)
  grid = torch.stack([src[0] / (w - 1) * 2 - 1, src[1] / (h - 1) * 2 - 1], dim=-1).reshape(1, h, w, 2).float()
  # The crop lies inside the image; border padding only covers sub-pixel overshoot at the far edge.
  return F.grid_sample(img[None], grid, mode='bilinear', padding_mode='border', align_corners=True)[0]


def warp_points_map(img_gt, A):
  # Move the sparse head/foot targets (2, H, W) through A; points that leave the image are dropped.
  ch, rows, cols = torch.nonzero(img_gt, as_tuple=True)
  vals = img_gt[ch, rows, cols]
  pts = torch.stack([cols.double(), rows.double(), torch.ones(len(cols), dtype=torch.float64)])
  moved = A @ pts
  c2, r2 = moved[0].round().long(), moved[1].round().long()
  H, W = img_gt.shape[-2:]
  keep = (c2 >= 0) & (c2 < W) & (r2 >= 0) & (r2 < H)
  out = torch.zeros_like(img_gt)
  out[ch[keep], r2[keep], c2[keep]] = vals[keep]
  return out


class AugDataset(torch.utils.data.Dataset):
  # Training-only wrapper around a frameDataset built with build_transform(normalize=False).
  # Returns (imgs, map_gt, imgs_gt, frame, extras); extras only holds the enabled keys:
  #   --dropview: 'view_mask' (N,) bool
  #   --aug:      'img_affine' (N, 3, 3) float64 per-view crop, 'flip' () bool BEV flip (map_gt already flipped)
  # Photometric and crop are per view and independent. Only torch RNG is used; DataLoader seeds it per worker.
  def __init__(self, base_set, aug=False, dropview=False, p_drop=0.25, crop_scale=(0.8, 1.0), p_flip=0.5):
    self.base_set, self.aug, self.dropview = base_set, aug, dropview
    self.p_drop, self.crop_scale, self.p_flip = p_drop, crop_scale, p_flip
    self.num_cam, self.full_hw = base_set.num_cam, base_set.img_shape
    self.img_kernel, self.map_kernel = base_set.img_kernel, base_set.map_kernel
    self.normalize = T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

  def __len__(self):
    return len(self.base_set)

  def __getitem__(self, index):
    imgs, map_gt, imgs_gt, frame = self.base_set[index]
    extras = {}
    if self.dropview:
      extras['view_mask'] = sample_view_mask(self.num_cam, self.p_drop)
    if self.aug:
      imgs, imgs_gt = imgs.clone(), list(imgs_gt)
      affines = torch.eye(3, dtype=torch.float64).repeat(self.num_cam, 1, 1)
      for cam in range(self.num_cam):
        # Dropped views are zeroed in the model anyway; skip their augmentation.
        if self.dropview and not extras['view_mask'][cam]:
          continue
        affines[cam] = sample_crop_affine(self.full_hw, self.crop_scale)
        imgs[cam] = warp_image_affine(photometric(imgs[cam]), affines[cam], self.full_hw)
        imgs_gt[cam] = warp_points_map(imgs_gt[cam], affines[cam])
      flip = torch.rand(()) < self.p_flip
      # The model flips the warped features along the map width when flip is set; flip the target with them.
      if flip:
        map_gt = map_gt.flip(-1)
      extras['img_affine'] = affines
      extras['flip'] = flip
    return self.normalize(imgs), map_gt, imgs_gt, frame, extras


def freeze_stem(model):
  # Freeze resnet18 conv1, bn1 and layer1 (base_pt1 = [conv1, bn1, relu, maxpool, layer1, layer2, layer3]).
  frozen = [model.base_pt1[0], model.base_pt1[1], model.base_pt1[4]]
  for m in frozen:
    for p in m.parameters():
      p.requires_grad = False
  return frozen


def set_frozen_bn_eval(frozen):
  # Keep BN running stats fixed in the frozen layers; call after every model.train().
  for m in frozen:
    for mod in m.modules():
      if isinstance(mod, torch.nn.BatchNorm2d):
        mod.eval()


# MVDet main.py defaults.
EPOCHS = 10
LR = 0.1
MOMENTUM = 0.5
WEIGHT_DECAY = 5e-4
MAX_GRAD_NORM = 10.0


def build_optimizer(model, steps_per_epoch, epochs=EPOCHS, lr=LR):
  # MVDet's SGD + OneCycleLR (starts at lr/25, peaks at lr after 30% of the steps), on trainable params only.
  params = [p for p in model.parameters() if p.requires_grad]
  optimizer = torch.optim.SGD(params, lr=lr, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
  scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, steps_per_epoch=steps_per_epoch,
                                                  epochs=epochs)
  return params, optimizer, scheduler


def train_step(model, criterion, dataset, params, optimizer, scheduler, data, map_gt, imgs_gt,
               device, amp_dtype=torch.bfloat16, extras=None):
  # One bf16 forward, fp32 loss, backward, grad clip and step. Skips the step if the loss is not finite.
  # extras: AugDataset's view_mask / img_affine / flip, passed to the model as keyword arguments.
  # Returns (loss, map_res, pre-clip grad norm, stepped).
  extras = {k: v.to(device, non_blocking=True) for k, v in (extras or {}).items()}
  optimizer.zero_grad(set_to_none=True)
  with torch.autocast('cuda', dtype=amp_dtype):
    map_res, imgs_res = model(data.to(device, non_blocking=True), **extras)
  # bf16 has fp32 range, so no GradScaler is needed.
  loss = compute_loss(criterion, dataset, map_res, imgs_res, map_gt, imgs_gt, view_mask=extras.get('view_mask'))
  if not torch.isfinite(loss):
    return loss.item(), map_res, float('nan'), False
  loss.backward()
  grad_norm = torch.nn.utils.clip_grad_norm_(params, max_norm=MAX_GRAD_NORM).item()
  if not math.isfinite(grad_norm):
    return loss.item(), map_res, grad_norm, False
  optimizer.step()
  scheduler.step()
  return loss.item(), map_res, grad_norm, True


def memory_test(root=DATA_ROOT, device='cuda:0', iters=20, img_size=IMG_SIZE, amp_dtype=torch.bfloat16):
  """Build the model, run `iters` forward+backward steps with bf16 autocast at batch size 1,
  and print the peak CUDA memory. No checkpoint is saved."""
  torch.backends.cudnn.benchmark = True
  base = Wildtrack(root)
  dataset = frameDataset(base, train=True, transform=build_transform(img_size), grid_reduce=4, img_reduce=4,
                         force_download=False)
  loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=True, num_workers=2, pin_memory=True)

  model = PerspTransDetector(dataset, 'resnet18', device=device)
  frozen = freeze_stem(model)
  model.train()
  set_frozen_bn_eval(frozen)
  criterion = GaussianMSE().to(device)
  # Same optimizer and schedule as the real run, so the optimizer state counts toward the peak.
  params, optimizer, scheduler = build_optimizer(model, len(loader))

  torch.cuda.reset_peak_memory_stats(device)
  print(f'memtest: img {img_size}, batch 1, AMP {amp_dtype}, {iters} iters on {torch.cuda.get_device_name(device)}')
  t0 = time.time()
  it = 0
  while it < iters:
    for data, map_gt, imgs_gt, _ in loader:
      # lr used by this step, read before the scheduler advances.
      lr = optimizer.param_groups[0]['lr']
      loss, _, grad_norm, _ = train_step(model, criterion, dataset, params, optimizer, scheduler,
                                         data, map_gt, imgs_gt, device, amp_dtype)
      it += 1
      print(f'  iter {it:2d}  loss {loss:.6f}  lr {lr:.6f}  grad_norm {grad_norm:.3f}')
      if it >= iters:
        break
  torch.cuda.synchronize(device)
  dt = time.time() - t0
  peak = torch.cuda.max_memory_allocated(device)
  total = torch.cuda.get_device_properties(device).total_memory
  print(f'max_memory_allocated: {peak / 2**30:.2f} GiB of {total / 2**30:.2f} GiB  ({iters / dt:.2f} it/s)')
  return peak


class PythonEval:
  # Stands in for MVDet's evaluate() (which tries matlab first) and keeps the last metrics.
  # gt.txt covers all 400 frames, so the evaluated (test) frames are passed explicitly.
  def __init__(self, frames):
    self.frames = list(frames)
    self.last = None

  def __call__(self, res_fpath, gt_fpath, dataset_name):
    # Returns (recall, precision, MODA, MODP), all in percent.
    self.last = evaluateDetection_py(res_fpath, gt_fpath, dataset_name, frames=self.frames)
    return self.last


class NaNAbort(RuntimeError):
  pass


class Bf16Trainer(mvdet_trainer.PerspectiveTrainer):
  # MVDet's PerspectiveTrainer with our train loop (bf16, frozen stem, clipping, NaN guard); test() is reused.
  def __init__(self, model, criterion, logdir, denormalize, frozen, params, device, cls_thres=0.4,
               max_nan_skips=10):
    super().__init__(model, criterion, logdir, denormalize, cls_thres)
    self.frozen, self.params, self.device = frozen, params, device
    self.max_nan_skips = max_nan_skips
    self.n_nan_total = 0

  def train(self, epoch, data_loader, optimizer, scheduler, max_iters=None, log_interval=10):
    self.model.train()
    set_frozen_bn_eval(self.frozen)
    dataset = data_loader.dataset
    n_iters = len(data_loader) if max_iters is None else min(max_iters, len(data_loader))
    losses, n_done, n_clipped, n_nan, max_norm = 0.0, 0, 0, 0, 0.0
    precision_s, recall_s = AverageMeter(), AverageMeter()
    t0 = time.time()
    for batch_idx, batch in enumerate(data_loader):
      if batch_idx >= n_iters:
        break
      data, map_gt, imgs_gt = batch[:3]
      # AugDataset adds a fifth item with the DropView / augmentation parameters.
      extras = batch[4] if len(batch) > 4 else None
      loss, map_res, grad_norm, stepped = train_step(self.model, self.criterion, dataset, self.params,
                                                     optimizer, scheduler, data, map_gt, imgs_gt, self.device,
                                                     extras=extras)
      if not stepped:
        n_nan += 1
        self.n_nan_total += 1
        print(f'  epoch {epoch} batch {batch_idx + 1}: non-finite loss/grad (loss {loss}, grad {grad_norm}), '
              f'step skipped ({self.n_nan_total}/{self.max_nan_skips})')
        if self.n_nan_total >= self.max_nan_skips:
          raise NaNAbort(f'{self.n_nan_total} non-finite steps')
        continue
      losses += loss
      n_done += 1
      max_norm = max(max_norm, grad_norm)
      n_clipped += int(grad_norm > MAX_GRAD_NORM)
      # Same per-batch precision/recall as MVDet's trainer.
      pred = (map_res > self.cls_thres).int().to(map_gt.device)
      true_positive = (pred.eq(map_gt) * pred.eq(1)).sum().item()
      false_positive = pred.sum().item() - true_positive
      false_negative = map_gt.sum().item() - true_positive
      precision_s.update(true_positive / (true_positive + false_positive + 1e-4))
      recall_s.update(true_positive / (true_positive + false_negative + 1e-4))
      if (batch_idx + 1) % log_interval == 0:
        print(f'Train Epoch: {epoch}, Batch: {batch_idx + 1}/{n_iters}, Loss: {losses / n_done:.6f}, '
              f'lr {optimizer.param_groups[0]["lr"]:.5f}, max grad norm {max_norm:.2f}, '
              f'Time: {time.time() - t0:.1f}')
    stats = {
      'train_loss': losses / max(n_done, 1),
      'lr_end': optimizer.param_groups[0]['lr'],
      'max_grad_norm': max_norm,
      'n_clipped': n_clipped,
      'n_nan_skipped': n_nan,
    }
    print(f'Train Epoch: {epoch} done, Loss: {stats["train_loss"]:.6f}, prec {precision_s.avg * 100:.1f}%, '
          f'recall {recall_s.avg * 100:.1f}%, Time: {time.time() - t0:.1f}')
    return stats


CSV_FIELDS = ['epoch', 'train_loss', 'MODA', 'MODP', 'precision', 'recall', 'time',
              'lr_end', 'max_grad_norm', 'n_clipped', 'n_nan_skipped']


def save_checkpoint(path, model, optimizer, scheduler, epoch, n_nan_total):
  # Full training state. Sampling grids are rebuilt from calibration, so they are not saved.
  torch.save({
    'epoch': epoch,
    'model': model.state_dict(),
    'optimizer': optimizer.state_dict(),
    'scheduler': scheduler.state_dict(),
    'n_nan_total': n_nan_total,
  }, path)


def run_training(args):
  run = 'smoke' if args.smoke else args.run
  device = args.device
  ckpt_dir = os.path.join(OUT_DIR, 'checkpoints', run)
  res_dir = os.path.join(OUT_DIR, 'results', run)
  csv_path = os.path.join(OUT_DIR, 'results', f'{run}_log.csv')
  last_path = os.path.join(ckpt_dir, 'last.pth')
  if args.smoke:
    # The smoke run always starts fresh.
    for path in [last_path, csv_path]:
      if os.path.exists(path):
        os.remove(path)
  elif args.resume and not os.path.exists(last_path):
    raise FileNotFoundError(f'--resume given but {last_path} does not exist')
  elif not args.resume and os.path.exists(last_path):
    raise FileExistsError(f'{last_path} exists; pass --resume or pick another --run')
  os.makedirs(ckpt_dir, exist_ok=True)
  os.makedirs(res_dir, exist_ok=True)

  torch.manual_seed(args.seed)
  np.random.seed(args.seed)
  torch.backends.cudnn.benchmark = True
  base = Wildtrack(args.root)
  transform = build_transform()
  # force_download=False: gt.txt is only rebuilt when missing, so a second process never rewrites it
  # while a running job's eval is reading it.
  train_set = frameDataset(base, train=True, transform=transform, grid_reduce=4, img_reduce=4, force_download=False)
  test_set = frameDataset(base, train=False, transform=transform, grid_reduce=4, img_reduce=4, force_download=False)
  train_data = train_set
  if args.aug or args.dropview:
    raw_set = frameDataset(base, train=True, transform=build_transform(normalize=False), grid_reduce=4,
                           img_reduce=4, force_download=False)
    train_data = AugDataset(raw_set, aug=args.aug, dropview=args.dropview)
  # Shuffle order is reseeded every epoch so a resumed run sees the same order as an uninterrupted one.
  shuffle_gen = torch.Generator()
  train_loader = torch.utils.data.DataLoader(train_data, batch_size=1, shuffle=True, num_workers=args.num_workers,
                                             pin_memory=True, generator=shuffle_gen)
  test_loader = torch.utils.data.DataLoader(test_set, batch_size=1, shuffle=False, num_workers=args.num_workers,
                                            pin_memory=True)

  model = PerspTransDetector(train_set, 'resnet18', device=device)
  frozen = freeze_stem(model)
  # The schedule is always the full run's, so --smoke exercises the real starting lr.
  params, optimizer, scheduler = build_optimizer(model, len(train_loader), args.epochs, args.lr)
  criterion = GaussianMSE().to(device)
  denormalize = img_color_denormalize(IMAGENET_MEAN, IMAGENET_STD)
  trainer = Bf16Trainer(model, criterion, res_dir, denormalize, frozen, params, device, args.cls_thres)
  python_eval = PythonEval(test_set.map_gt.keys())
  # Route MVDet's test() to the Python MODA evaluation instead of matlab.
  mvdet_trainer.evaluate = python_eval

  start_epoch = 1
  if args.resume:
    ckpt = torch.load(last_path, map_location=device)
    model.load_state_dict(ckpt['model'])
    optimizer.load_state_dict(ckpt['optimizer'])
    scheduler.load_state_dict(ckpt['scheduler'])
    trainer.n_nan_total = ckpt['n_nan_total']
    start_epoch = ckpt['epoch'] + 1
    print(f'resumed {run} from epoch {ckpt["epoch"]}')

  epochs = 1 if args.smoke else args.epochs
  max_iters = 20 if args.smoke else None
  print(f'run {run}: epochs {start_epoch}..{epochs}, {len(train_loader)} iters/epoch'
        + (f' (capped at {max_iters})' if max_iters else '') + f', lr {args.lr}, bf16, frozen stem'
        + f', aug {args.aug}, dropview {args.dropview}')
  for epoch in range(start_epoch, epochs + 1):
    t0 = time.time()
    shuffle_gen.manual_seed(args.seed + epoch)
    try:
      stats = trainer.train(epoch, train_loader, optimizer, scheduler, max_iters, args.log_interval)
    except NaNAbort as e:
      abort_path = os.path.join(ckpt_dir, f'nan_abort_epoch{epoch:02d}.pth')
      save_checkpoint(abort_path, model, optimizer, scheduler, epoch - 1, trainer.n_nan_total)
      print(f'ABORT: {e}. Saved {abort_path}; last.pth still holds the last completed epoch.')
      sys.exit(1)
    # MVDet's test() in fp32, writing detections to res_dir and scoring them with the Python evaluation.
    trainer.test(test_loader, os.path.join(res_dir, 'test.txt'), train_set.gt_fpath)
    recall, precision, moda, modp = python_eval.last
    save_checkpoint(last_path, model, optimizer, scheduler, epoch, trainer.n_nan_total)
    torch.save(model.state_dict(), os.path.join(ckpt_dir, f'epoch_{epoch:02d}.pth'))
    row = {'epoch': epoch, 'MODA': moda, 'MODP': modp, 'precision': precision, 'recall': recall,
           'time': time.time() - t0, **stats}
    new_file = not os.path.exists(csv_path)
    with open(csv_path, 'a', newline='') as f:
      writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
      if new_file:
        writer.writeheader()
      writer.writerow({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in row.items()})
    print(f'epoch {epoch}: MODA {moda:.1f}  MODP {modp:.1f}  prec {precision:.1f}  recall {recall:.1f}  '
          f'-> {csv_path}')


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--memtest', action='store_true', help='run the bf16 AMP memory test and exit')
  parser.add_argument('--smoke', action='store_true', help='1 epoch capped at 20 iters + full test eval')
  parser.add_argument('--run', help='run name: outputs/checkpoints/<run>/, outputs/results/<run>_log.csv')
  parser.add_argument('--resume', action='store_true', help='continue <run> from its last.pth')
  parser.add_argument('--dropview', action='store_true', help='train-time DropView: drop each view with p=0.25')
  parser.add_argument('--aug', action='store_true',
                      help='train-time photometric + per-view crop (per-sample grids) + BEV flip')
  parser.add_argument('--root', default=DATA_ROOT)
  parser.add_argument('--device', default='cuda:0')
  parser.add_argument('--iters', type=int, default=20, help='memtest iterations')
  parser.add_argument('--epochs', type=int, default=EPOCHS)
  parser.add_argument('--lr', type=float, default=LR)
  parser.add_argument('--cls_thres', type=float, default=0.4)
  parser.add_argument('--seed', type=int, default=1)
  parser.add_argument('-j', '--num_workers', type=int, default=4)
  parser.add_argument('--log_interval', type=int, default=10)
  args = parser.parse_args()
  if args.memtest:
    memory_test(args.root, args.device, args.iters)
  elif args.smoke or args.run:
    run_training(args)
  else:
    parser.error('pass --memtest, --smoke or --run <name>')


if __name__ == '__main__':
  main()
