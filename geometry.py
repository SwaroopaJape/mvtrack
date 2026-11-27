"""Thin wrappers around MVDet's Wildtrack geometry.

All conversions delegate to mvdet/multiview_detector (Wildtrack dataset class
and utils/projection.py). Nothing here re-derives the math.
"""
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(REPO, 'data', 'Wildtrack')

# MVDet is vendored as a plain folder; make its package importable.
sys.path.insert(0, os.path.join(REPO, 'mvdet'))
from multiview_detector.datasets.Wildtrack import Wildtrack  # noqa: E402
from multiview_detector.utils.projection import (  # noqa: E402
  get_imagecoord_from_worldcoord,
  get_worldcoord_from_imagecoord,
)

_base = None


def get_base(root=DATA_ROOT):
  """Cached MVDet Wildtrack object (loads the 7 calibrations once)."""
  global _base
  if _base is None or _base.root != root:
    _base = Wildtrack(root)
  return _base


def pos_to_grid(pos, root=DATA_ROOT):
  """positionID (int or array) -> grid (x, y), shape (2,) or (2, N)."""
  return get_base(root).get_worldgrid_from_pos(np.asarray(pos))


def grid_to_world(grid, root=DATA_ROOT):
  """grid (x, y) -> world ground coords in cm, shape (2,) or (2, N)."""
  return get_base(root).get_worldcoord_from_worldgrid(np.asarray(grid))


def pos_to_world(pos, root=DATA_ROOT):
  """positionID -> world ground coords in cm, shape (2,) or (2, N)."""
  return get_base(root).get_worldcoord_from_pos(np.asarray(pos))


def world_to_pixel(world_xy, cam, root=DATA_ROOT):
  """World ground point(s) (Z=0, cm) -> pixel (u, v) in camera `cam` (0-based).

  world_xy: shape (2,) or (2, N). Returns the same shape.
  """
  base = get_base(root)
  w = np.asarray(world_xy, dtype=float)
  single = w.ndim == 1
  if single:
    w = w.reshape(2, 1)
  uv = get_imagecoord_from_worldcoord(w, base.intrinsic_matrices[cam], base.extrinsic_matrices[cam])
  return uv[:, 0] if single else uv


def pixel_to_world(uv, cam, root=DATA_ROOT):
  """Pixel(s) (u, v) in camera `cam` -> world ground point (Z=0, cm)."""
  base = get_base(root)
  p = np.asarray(uv, dtype=float)
  single = p.ndim == 1
  if single:
    p = p.reshape(2, 1)
  w = get_worldcoord_from_imagecoord(p, base.intrinsic_matrices[cam], base.extrinsic_matrices[cam])
  return w[:, 0] if single else w


def pos_to_pixel(pos, cam, root=DATA_ROOT):
  """positionID -> pixel (u, v) in camera `cam`."""
  return world_to_pixel(pos_to_world(pos, root), cam, root)
