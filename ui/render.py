"""Drawing functions shared by analysis.ipynb and the UI. Plotting only: every function takes data
(numpy arrays / lists of dicts) and a matplotlib Axes; nothing here computes results.

Ground-plane plots use metres, with the 36 m world Y axis horizontal and the 12 m world X axis vertical
(X = -3 m at the top), matching the 120 x 360 BEV map orientation.
"""
import os

import matplotlib.pyplot as plt
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORT_FIGS = os.path.join(REPO, 'report', 'figs')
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


def save(fig, name, out_dir=REPORT_FIGS):
  """Save as <out_dir>/<name>.pdf and .png (200 dpi). Returns the two paths."""
  os.makedirs(out_dir, exist_ok=True)
  paths = [os.path.join(out_dir, f'{name}.{ext}') for ext in ('pdf', 'png')]
  fig.savefig(paths[0], bbox_inches='tight')
  fig.savefig(paths[1], bbox_inches='tight', dpi=200)
  return paths
