"""Drawing functions used by analysis.ipynb. Plotting only: every function takes data
(numpy arrays / lists of dicts) and a matplotlib Axes; nothing here computes results. The one exception is
render_failure_gif, which gets its data from tracker.failure_demo (cached detections + tracker code).

Ground-plane plots use metres, with the 36 m world Y axis horizontal and the 12 m world X axis vertical
(X = -3 m at the top), matching the 120 x 360 BEV map orientation.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO = os.path.dirname(os.path.abspath(__file__))
FIGS_DIR = os.path.join(REPO, 'figs')
# World extent of the Wildtrack grid in metres: X in [-3, 9), Y in [-9, 27).
X_RANGE = (-3.0, 9.0)
Y_RANGE = (-9.0, 27.0)
# imshow extent for a (120, 360) map: (left, right, bottom, top) = (Y min, Y max, X max, X min).
MAP_EXTENT = (Y_RANGE[0], Y_RANGE[1], X_RANGE[1], X_RANGE[0])
METHOD_COLORS = {'late_fusion': '#1f77b4', 'run_a': '#d62728', 'run_b': '#2ca02c', 'run_c': '#ff7f0e',
                 'run_d': '#8c564b'}
CONFIG_STYLES = {'plain': ('#7f7f7f', '-'), 'visibility-aware': ('#9467bd', '-'),
                 'adaptive R': ('#ff7f0e', '--'), 'adaptive coasting': ('#17becf', '--')}


def method_color(method, i=0):
  return METHOD_COLORS.get(method, plt.cm.tab10(i % 10))


def grid_to_m(grid_xy):
  """Full-resolution grid units (n, 2) -> world metres (n, 2); 2.5 cm cells, origin (-300, -900) cm."""
  g = np.asarray(grid_xy, dtype=float).reshape(-1, 2)
  return np.stack([-3.0 + 0.025 * g[:, 0], -9.0 + 0.025 * g[:, 1]], axis=1)


def ground_axes(ax, title=None):
  ax.set_xlim(*Y_RANGE)
  ax.set_ylim(X_RANGE[1], X_RANGE[0])
  ax.set_aspect('equal')
  ax.set_xlabel('world Y (m)')
  ax.set_ylabel('world X (m)')
  if title:
    ax.set_title(title, fontsize=9)


def bev_heatmap(ax, heat, gt_grid=None, det_grid=None, title=None):
  """BEV score map with GT (white circles) and detections (cyan crosses), both in grid units."""
  im = ax.imshow(heat, extent=MAP_EXTENT, cmap='magma', interpolation='nearest', aspect='equal')
  if gt_grid is not None and len(gt_grid):
    m = grid_to_m(gt_grid)
    ax.scatter(m[:, 1], m[:, 0], s=40, facecolors='none', edgecolors='white', linewidths=1.0, label='GT')
  if det_grid is not None and len(det_grid):
    m = grid_to_m(det_grid)
    ax.scatter(m[:, 1], m[:, 0], s=25, marker='x', c='cyan', linewidths=1.0, label='detections')
  ground_axes(ax, title)
  ax.legend(loc='upper right', fontsize=7, framealpha=0.6)
  return im


def robustness_curve(ax, summary, metric, methods=None):
  """Mean +- sample sd over camera subsets vs number of cameras. summary rows: method, n_cams,
  <metric>_mean, <metric>_sd, n_subsets. A NaN sd (single subset, n = 7) leaves no band at that point."""
  methods = methods or list(dict.fromkeys(r['method'] for r in summary))
  for i, method in enumerate(methods):
    sel = sorted((r for r in summary if r['method'] == method), key=lambda r: r['n_cams'])
    if not sel:
      continue
    n = np.array([r['n_cams'] for r in sel])
    mean = np.array([r[f'{metric}_mean'] for r in sel])
    sd = np.array([r[f'{metric}_sd'] for r in sel])
    color = method_color(method, i)
    ax.plot(n, mean, 'o-', color=color, label=method, markersize=4)
    ax.fill_between(n, mean - sd, mean + sd, color=color, alpha=0.2, linewidth=0)
  ax.set_xlabel('number of cameras')
  ax.set_ylabel(f'{metric} (%)')
  ax.set_xticks(range(1, 8))
  ax.invert_xaxis()
  ax.grid(alpha=0.3)
  ax.legend(fontsize=8)


def dynamic_failure(ax, timeline, title=None, frame_step=5, dt=0.5):
  """Windowed IDF1 over time per tracker config, failure moments as dashed lines.
  timeline: {'failures': [(frame, cam)], config: (n, 2) array of (frame, IDF1)}."""
  t0 = None
  for config, series in timeline.items():
    if config == 'failures':
      continue
    t0 = series[0, 0] if t0 is None else t0
    color, style = CONFIG_STYLES.get(config, ('k', '-'))
    ax.plot((series[:, 0] - t0) / frame_step * dt, series[:, 1], style, color=color, label=config)
  for frame, cam in timeline['failures']:
    x = (frame - t0) / frame_step * dt
    ax.axvline(x, color='#d62728', linestyle=':', linewidth=1)
    # x in data units, y in axes fraction, so the label sits at the bottom of the plot.
    ax.text(x, 0.02, f' C{cam + 1} off', color='#d62728', fontsize=7, rotation=90, va='bottom',
            transform=ax.get_xaxis_transform())
  ax.set_xlabel('time (s)')
  ax.set_ylabel('IDF1, trailing window (%)')
  ax.grid(alpha=0.3)
  ax.legend(fontsize=8, loc='upper right')
  if title:
    ax.set_title(title, fontsize=9)


def trajectories(ax, rows, title=None, min_len=2, frame_step=5):
  """Track rows (frame, id, x_m, y_m) as lines coloured by ID; a dot marks each track's last position.
  Lines break where a track has no output for a frame (coasting), instead of jumping across the gap."""
  cmap = plt.cm.tab20
  ids = np.unique(rows[:, 1]) if len(rows) else []
  for i, tid in enumerate(ids):
    tr = rows[rows[:, 1] == tid]
    tr = tr[np.argsort(tr[:, 0])]
    if len(tr) < min_len:
      continue
    color = cmap(i % 20)
    breaks = np.where(np.diff(tr[:, 0]) > frame_step)[0] + 1
    for seg in np.split(tr, breaks):
      ax.plot(seg[:, 3], seg[:, 2], '-', color=color, linewidth=1.2)
    ax.plot(tr[-1, 3], tr[-1, 2], 'o', color=color, markersize=3)
  ground_axes(ax, title)


def save(fig, name, out_dir=FIGS_DIR):
  """Save as <out_dir>/<name>.pdf and .png (200 dpi). Returns the two paths."""
  os.makedirs(out_dir, exist_ok=True)
  paths = [os.path.join(out_dir, f'{name}.{ext}') for ext in ('pdf', 'png')]
  fig.savefig(paths[0], bbox_inches='tight')
  fig.savefig(paths[1], bbox_inches='tight', dpi=200)
  return paths


# 60 qualitative colours. tab20/20b/20c group shades of one hue next to each other, so track IDs are
# mapped with a stride coprime to 60 (id_color): consecutive IDs land in different hue groups.
ID_COLORS = [plt.cm.tab20(i) for i in range(20)] + [plt.cm.tab20b(i) for i in range(20)] + \
  [plt.cm.tab20c(i) for i in range(20)]
ID_STRIDE = 23
CAM_ACTIVE = '#1f5fbf'
CAM_FAILED = '#9a9a9a'
# Margin (m) around the plaza where cameras outside it are drawn.
CAM_MARGIN = 1.2


def id_color(tid):
  return ID_COLORS[(int(tid) * ID_STRIDE) % len(ID_COLORS)]


def camera_ground_positions():
  """Camera centres (-R^T t from the extrinsics) projected to the ground, metres (7, 2) as world (x, y).
  Centres outside the plaza are clamped to a band CAM_MARGIN outside its edge; cameras that then coincide
  (C1 and C4 hang on the same building) are spread 1.5 m apart along world Y."""
  import geometry
  base = geometry.get_base()
  pos = []
  for E in base.extrinsic_matrices:
    R, t = E[:, :3], E[:, 3]
    pos.append((-R.T @ t)[:2] / 100)
  pos = np.array(pos)
  pos[:, 0] = np.clip(pos[:, 0], X_RANGE[0] - CAM_MARGIN / 2, X_RANGE[1] + CAM_MARGIN / 2)
  pos[:, 1] = np.clip(pos[:, 1], Y_RANGE[0] - CAM_MARGIN / 2, Y_RANGE[1] + CAM_MARGIN / 2)
  for i in range(len(pos)):
    for j in range(i):
      if np.linalg.norm(pos[i] - pos[j]) < 1.0:
        pos[i, 1] += 1.5
  return pos


def failure_panel(ax, frame, demo, config, cam_pos, trail=5, ring_frames=2, frame_step=5):
  """One ground-plane panel of the failure GIF at `frame`: GT (faint grey), confirmed tracks (dot + trail,
  colour per ID), ID-switch rings (for ring_frames frames), cameras (blue active, grey x failed)."""
  ax.set_xlim(Y_RANGE[0] - CAM_MARGIN, Y_RANGE[1] + CAM_MARGIN)
  ax.set_ylim(X_RANGE[1] + CAM_MARGIN, X_RANGE[0] - CAM_MARGIN)
  ax.set_aspect('equal')
  ax.set_xticks([])
  ax.set_yticks([])
  ax.add_patch(plt.Rectangle((Y_RANGE[0], X_RANGE[0]), Y_RANGE[1] - Y_RANGE[0], X_RANGE[1] - X_RANGE[0],
                             facecolor='#f7f7f7', edgecolor='#555555', linewidth=1))
  gt = demo['gt'][demo['gt'][:, 0] == frame]
  ax.scatter(gt[:, 3], gt[:, 2], s=10, c='#b0b0b0', alpha=0.6, linewidths=0, zorder=2)
  hyp = demo[config]['hyp']
  window = hyp[(hyp[:, 0] <= frame) & (hyp[:, 0] > frame - trail * frame_step)]
  for tid in np.unique(window[:, 1]):
    tr = window[window[:, 1] == tid]
    tr = tr[np.argsort(tr[:, 0])]
    color = id_color(tid)
    ax.plot(tr[:, 3], tr[:, 2], '-', color=color, linewidth=1.5, alpha=0.7, zorder=3)
    if tr[-1, 0] == frame:
      ax.scatter(tr[-1, 3], tr[-1, 2], s=36, color=color, edgecolors='k', linewidths=0.4, zorder=4)
  sw = demo[config]['switches']
  recent = sw[(sw[:, 0] <= frame) & (sw[:, 0] > frame - ring_frames * frame_step)]
  ax.scatter(recent[:, 3], recent[:, 2], s=260, facecolors='none', edgecolors='#d62728', linewidths=2,
             zorder=5)
  active = demo['active'][frame]
  for cam, (x, y) in enumerate(cam_pos):
    on = cam in active
    color = CAM_ACTIVE if on else CAM_FAILED
    ax.scatter(y, x, s=90, marker='s', color=color, zorder=6)
    if not on:
      ax.scatter(y, x, s=90, marker='x', color='k', linewidths=1.5, zorder=7)
    ax.text(y, x - 0.75, f'C{cam + 1}', color=color, fontsize=9, ha='center', va='bottom', weight='bold',
            zorder=7)
  n_sw = int((sw[:, 0] <= frame).sum())
  label = 'plain tracker' if config == 'plain' else 'visibility-aware tracker'
  ax.set_title(f'{label}: {n_sw} ID switches so far', fontsize=11, loc='left')


def render_failure_gif(detector, seed, out_path=None, demo=None, title_note='example seed', fps=2, width_px=1200,
                       still_frames=(), still_dir=None):
  """Dynamic-failure demo GIF: plain (top) vs visibility-aware (bottom) tracking on the same detections and
  failure schedule. matplotlib draws each frame, Pillow writes the GIF (default FIGS_DIR/demo_failure.gif).
  still_frames (frame numbers) are also saved as PNGs to still_dir. Returns the GIF path."""
  out_path = os.path.join(FIGS_DIR, 'demo_failure.gif') if out_path is None else out_path
  import tracker
  demo = tracker.failure_demo(detector, seed) if demo is None else demo
  if demo is None:
    raise ValueError(f'{detector}: missing detections for failure seed {seed}')
  frames = tracker.TEST_FRAMES
  cam_pos = camera_ground_positions()
  dpi = 100
  fig, axes = plt.subplots(2, 1, figsize=(width_px / dpi, 0.8 * width_px / dpi), dpi=dpi)
  fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.06, hspace=0.12)
  fig.text(0.02, 0.97, f'{detector} detections, failure seed {seed} ({title_note})', fontsize=13, va='center')
  caption = fig.text(0.02, 0.02, '', fontsize=10, va='center')
  images = []
  for frame in frames:
    for ax in axes:
      ax.clear()
    failure_panel(axes[0], frame, demo, 'plain', cam_pos)
    failure_panel(axes[1], frame, demo, 'visibility-aware', cam_pos)
    active = demo['active'][frame]
    failed = [f'C{c + 1}@{f}' for f, c in demo['failures'] if f <= frame]
    caption.set_text(
             f'frame {frame}   active: {" ".join(f"C{c + 1}" for c in active)}'
             f'   failed: {", ".join(failed) if failed else "none"}   cumulative ID switches: plain '
             f'{int((demo["plain"]["switches"][:, 0] <= frame).sum())}, visibility-aware '
             f'{int((demo["visibility-aware"]["switches"][:, 0] <= frame).sum())}')
    fig.canvas.draw()
    rgb = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
    if frame in still_frames and still_dir:
      os.makedirs(still_dir, exist_ok=True)
      rgb.save(os.path.join(still_dir, f'{detector}_seed{seed}_frame{frame}.png'))
    images.append(rgb.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
  plt.close(fig)
  os.makedirs(os.path.dirname(out_path), exist_ok=True)
  images[0].save(out_path, save_all=True, append_images=images[1:], duration=int(1000 / fps), loop=0,
                 optimize=True)
  return out_path
