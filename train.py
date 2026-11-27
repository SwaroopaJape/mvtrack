"""Training entry point for MVDet on Wildtrack (single GPU).

For now this only contains a memory test. Run it once the data is in place:
  uv run python train.py --memtest
"""
import argparse
import os
import sys
import time

import torch
import torchvision.transforms as T

REPO = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(REPO, 'data', 'Wildtrack')
sys.path.insert(0, os.path.join(REPO, 'mvdet'))
from multiview_detector.datasets import Wildtrack, frameDataset  # noqa: E402
from multiview_detector.loss.gaussian_mse import GaussianMSE  # noqa: E402
from multiview_detector.models.persp_trans_detector import PerspTransDetector  # noqa: E402

# Input resolution used by MVDet's main.py (H, W).
IMG_SIZE = (720, 1280)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transform(img_size=IMG_SIZE):
  return T.Compose([
    T.Resize(list(img_size)),
    T.ToTensor(),
    T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
  ])


def compute_loss(criterion, dataset, map_res, imgs_res, map_gt, imgs_gt, alpha=1.0):
  # Same loss as MVDet's PerspectiveTrainer.train: BEV loss + alpha * mean per-view loss.
  img_loss = 0
  for img_res, img_gt in zip(imgs_res, imgs_gt):
    img_loss += criterion(img_res, img_gt.to(img_res.device), dataset.img_kernel)
  map_loss = criterion(map_res, map_gt.to(map_res.device), dataset.map_kernel)
  return map_loss + img_loss / len(imgs_gt) * alpha


def memory_test(root=DATA_ROOT, device='cuda:0', iters=20, img_size=IMG_SIZE, amp_dtype=torch.float16):
  """Build the model, run `iters` forward+backward steps with AMP at batch size 1,
  and print the peak CUDA memory. No checkpoint is saved."""
  torch.backends.cudnn.benchmark = True
  base = Wildtrack(root)
  dataset = frameDataset(base, train=True, transform=build_transform(img_size), grid_reduce=4, img_reduce=4)
  loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=True, num_workers=2, pin_memory=True)

  model = PerspTransDetector(dataset, 'resnet18', device=device)
  model.train()
  criterion = GaussianMSE().to(device)
  # SGD with momentum as in MVDet, so the optimizer state counts toward the peak.
  optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.5, weight_decay=5e-4)
  # GradScaler is only needed for fp16; bf16 has fp32 range.
  scaler = torch.amp.GradScaler('cuda', enabled=(amp_dtype == torch.float16))

  torch.cuda.reset_peak_memory_stats(device)
  print(f'memtest: img {img_size}, batch 1, AMP {amp_dtype}, {iters} iters on {torch.cuda.get_device_name(device)}')
  t0 = time.time()
  it = 0
  while it < iters:
    for data, map_gt, imgs_gt, _ in loader:
      optimizer.zero_grad(set_to_none=True)
      with torch.autocast('cuda', dtype=amp_dtype):
        map_res, imgs_res = model(data.to(device, non_blocking=True))
        loss = compute_loss(criterion, dataset, map_res, imgs_res, map_gt, imgs_gt)
      scaler.scale(loss).backward()
      scaler.step(optimizer)
      scaler.update()
      it += 1
      print(f'  iter {it:2d}  loss {loss.item():.6f}')
      if it >= iters:
        break
  torch.cuda.synchronize(device)
  dt = time.time() - t0
  peak = torch.cuda.max_memory_allocated(device)
  total = torch.cuda.get_device_properties(device).total_memory
  print(f'max_memory_allocated: {peak / 2**30:.2f} GiB of {total / 2**30:.2f} GiB  ({dt / iters:.2f} s/iter)')
  return peak


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--memtest', action='store_true', help='run the AMP memory test and exit')
  parser.add_argument('--root', default=DATA_ROOT)
  parser.add_argument('--device', default='cuda:0')
  parser.add_argument('--iters', type=int, default=20)
  parser.add_argument('--bf16', action='store_true', help='use bfloat16 instead of float16 for AMP')
  args = parser.parse_args()
  if args.memtest:
    memory_test(args.root, args.device, args.iters, amp_dtype=torch.bfloat16 if args.bf16 else torch.float16)
  else:
    parser.error('training is not implemented yet; use --memtest')


if __name__ == '__main__':
  main()
