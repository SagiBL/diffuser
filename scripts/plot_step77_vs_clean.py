#!/usr/bin/env python3
"""
Create a per-sample combined plot overlaying the intermediate `step_77` (t=178)
clean estimator trajectory and the final `clean` (continued DDPM t=178->0)
trajectory on the Maze2D map.

Saves one image per matching sample ID into:
    logs/estimator_eval_ays_best/step77_vs_clean/<id>_comparison.png

Usage:
    python scripts/plot_step77_vs_clean.py
    # Or with custom paths / subset:
    python scripts/plot_step77_vs_clean.py \
        --step77_dir logs/estimator_eval_ays_best/step_77_waypoints \
        --clean_dir logs/estimator_eval_ays_best/clean_waypoints \
        --out_dir logs/estimator_eval_ays_best/step77_vs_clean
"""

import os
import re
import sys
import argparse
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from diffuser.datasets.d4rl import load_environment
from diffuser.utils.rendering import MAZE_BOUNDS


def parse_args():
    parser = argparse.ArgumentParser(
        description='Plot step_77 estimator vs continued clean DDPM trajectory on a single graph for each sample.'
    )
    parser.add_argument('--step77_dir', type=str,
                        default='logs/estimator_eval_ays_best/step_77_waypoints',
                        help='Folder containing step_77 <id>_waypoints.npy files')
    parser.add_argument('--clean_dir', type=str,
                        default='logs/estimator_eval_ays_best/clean_waypoints',
                        help='Folder containing clean <id>_waypoints.npy files')
    parser.add_argument('--out_dir', type=str,
                        default='logs/estimator_eval_ays_best/step77_vs_clean',
                        help='Output folder for per-sample combined comparison images')
    parser.add_argument('--dataset', type=str, default='maze2d-large-v1',
                        help='Maze2D dataset name for wall layout background (default: maze2d-large-v1)')
    parser.add_argument('--dpi', type=int, default=160,
                        help='Output image DPI (default: 160)')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='Optional maximum number of samples to plot (default: all matching samples)')
    parser.add_argument('--sample_indices', type=str, default=None,
                        help='Optional comma-separated sample IDs to plot (e.g. "0,1,2,96,105")')
    return parser.parse_args()


def index_waypoints(directory):
    mapping = {}
    if not os.path.isdir(directory):
        return mapping
    for fname in os.listdir(directory):
        m = re.match(r'^(\d+)_waypoints\.npy$', fname)
        if m:
            mapping[int(m.group(1))] = os.path.join(directory, fname)
    return mapping


def main():
    args = parse_args()

    step77_map = index_waypoints(args.step77_dir)
    clean_map = index_waypoints(args.clean_dir)

    common_ids = sorted(set(step77_map.keys()) & set(clean_map.keys()))
    if not common_ids:
        raise RuntimeError(
            f'No matching <id>_waypoints.npy files found between:\n'
            f'  step77_dir: {args.step77_dir} ({len(step77_map)} files)\n'
            f'  clean_dir : {args.clean_dir} ({len(clean_map)} files)'
        )

    if args.sample_indices is not None:
        wanted = [int(s.strip()) for s in args.sample_indices.split(',') if s.strip()]
        common_ids = [sid for sid in wanted if sid in step77_map and sid in clean_map]
    elif args.max_samples is not None:
        common_ids = common_ids[: args.max_samples]

    os.makedirs(args.out_dir, exist_ok=True)

    # Load exact Maze2D background walls
    env = load_environment(args.dataset)
    background = (env.maze_arr == 10).astype(np.float32) * 0.5
    _, iscale, _, jscale = MAZE_BOUNDS[args.dataset]

    print(
        f'[ plot_step77_vs_clean ] Plotting {len(common_ids)} matching sample(s) -> {args.out_dir}'
    )

    fig, ax = plt.subplots(figsize=(6, 6), dpi=args.dpi)
    fig.patch.set_facecolor('#ffffff')

    for idx_pos, sid in enumerate(common_ids):
        traj_77 = np.load(step77_map[sid])[:, :2]     # [H, 2] -> (y, x)
        traj_clean = np.load(clean_map[sid])[:, :2]   # [H, 2] -> (y, x)

        rmse = float(np.sqrt(np.mean((traj_77 - traj_clean) ** 2)))

        ax.clear()
        # Maze walls background in world coordinates: cell (r, c) covers [r-0.5, r+0.5] x [c-0.5, c+0.5]
        ax.imshow(
            background,
            extent=(-0.5, jscale - 0.5, iscale - 0.5, -0.5),
            cmap=plt.cm.binary,
            vmin=0.0,
            vmax=1.0,
            zorder=0,
        )

        # Plot step_77 (t=178) estimator
        ax.plot(
            traj_77[:, 1], traj_77[:, 0],
            color='#e67e22',
            linestyle='--',
            linewidth=2.2,
            alpha=0.90,
            zorder=3,
            label='step_77 estimator (t=178)',
        )

        # Plot final clean DDPM trajectory
        ax.plot(
            traj_clean[:, 1], traj_clean[:, 0],
            color='#1f77b4',
            linestyle='-',
            linewidth=2.4,
            alpha=0.95,
            zorder=4,
            label='clean (DDPM t=178→0)',
        )

        # Start & goal markers
        ax.scatter(
            [traj_clean[0, 1]], [traj_clean[0, 0]],
            color='#2ecc71', s=75, marker='o', edgecolors='black', linewidths=1.0, zorder=6, label='Start',
        )
        ax.scatter(
            [traj_clean[-1, 1]], [traj_clean[-1, 0]],
            color='#e74c3c', s=85, marker='X', edgecolors='black', linewidths=1.0, zorder=6, label='Goal',
        )

        ax.set_xlim(-0.5, jscale - 0.5)
        ax.set_ylim(iscale - 0.5, -0.5)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title(
            f'Sample {sid} | step_77 vs Clean (Pos RMSE = {rmse:.3f})',
            fontsize=11,
            fontweight='bold',
            pad=8,
        )
        ax.legend(loc='lower left', frameon=True, facecolor='white', framealpha=0.92, fontsize=8.5)

        out_path = os.path.join(args.out_dir, f'{sid}_comparison.png')
        fig.savefig(out_path, dpi=args.dpi, bbox_inches='tight')

        if (idx_pos + 1) % 50 == 0 or idx_pos == len(common_ids) - 1:
            print(f'  -> Saved {idx_pos + 1}/{len(common_ids)} comparison plots')

    plt.close(fig)
    print(f'[ plot_step77_vs_clean ] Done! Saved to: {args.out_dir}')


if __name__ == '__main__':
    main()
