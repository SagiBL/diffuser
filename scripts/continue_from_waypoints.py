#!/usr/bin/env python3
"""
Continue sampling with the original (unguided) Diffuser DDPM sampler starting
from intermediate clean-estimator waypoints (e.g. step_77_waypoints at t=178).

For each `<id>_waypoints.npy` (unnormalized clean estimate x_0_hat of shape [H, 4]):
  1. Normalizes observations and zero-actions to transition space [-1, 1].
  2. Forward-noises to timestep `t_start` via q(x_{t_start} | x_0_hat):
         x_{t_start} = sqrt(alpha_bar[t_start]) * x_0_hat
                     + noise_scale * sqrt(1 - alpha_bar[t_start]) * eps
     and pins start/goal endpoints via `apply_conditioning`.
  3. Runs the exact original Diffuser DDPM reverse loop (`diffusion.p_sample`,
     guide=None) from t = t_start down to t = 0.
  4. Saves:
       - Clean plan images   -> <out_images_dir>/<id>.png
       - Clean waypoints npy -> <out_waypoints_dir>/<id>_waypoints.npy

Usage:
    python scripts/continue_from_waypoints.py \
        --waypoints_dir logs/estimator_eval_ays_best/step_77_waypoints \
        --out_images_dir logs/estimator_eval_ays_best/clean \
        --out_waypoints_dir logs/estimator_eval_ays_best/clean_waypoints \
        --t_start 178
"""

import os
import re
import sys
import time
import argparse
import numpy as np

import matplotlib
matplotlib.use('Agg')
import imageio
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import diffuser.utils as utils
from diffuser.models.helpers import apply_conditioning


def parse_args():
    parser = argparse.ArgumentParser(
        description='Initialize original Diffuser DDPM from waypoint .npy estimates and finish sampling to t=0.'
    )
    parser.add_argument('--waypoints_dir', type=str,
                        default='logs/estimator_eval_ays_best/step_77_waypoints',
                        help='Input folder containing <id>_waypoints.npy files')
    parser.add_argument('--out_images_dir', type=str,
                        default='logs/estimator_eval_ays_best/clean',
                        help='Output folder for rendered clean plan PNG images')
    parser.add_argument('--out_waypoints_dir', type=str,
                        default='logs/estimator_eval_ays_best/clean_waypoints',
                        help='Output folder for final clean <id>_waypoints.npy files')
    parser.add_argument('--t_start', type=int, default=178,
                        help='Diffusion timestep t to re-noise waypoints to and resume DDPM from (default: 178 for step_77)')
    parser.add_argument('--noise_scale', type=float, default=1.0,
                        help='Forward-noising scale in q(x_{t_start} | x_0_hat): 1.0 = exact in-distribution DDPM (default: 1.0)')
    parser.add_argument('--dataset', type=str, default='maze2d-large-v1',
                        help='D4RL Maze2D dataset name (default: maze2d-large-v1)')
    parser.add_argument('--logbase', type=str, default='logs',
                        help='Base directory containing trained diffusion checkpoints (default: logs)')
    parser.add_argument('--horizon', type=int, default=384,
                        help='Planning horizon H (default: 384)')
    parser.add_argument('--n_diffusion_steps', type=int, default=256,
                        help='Number of trained diffusion timesteps T (default: 256)')
    parser.add_argument('--diffusion_loadpath', type=str, default=None,
                        help='Relative checkpoint path under logbase/dataset')
    parser.add_argument('--diffusion_epoch', type=str, default='latest',
                        help='Checkpoint epoch to load (default: latest)')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Torch device (default: cpu; use cuda if available)')
    parser.add_argument('--chunk_size', type=int, default=128,
                        help='Batch size per chunk during sampling to keep RAM bounded (default: 128)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='Optional limit on number of samples to process (default: all)')
    parser.add_argument('--no_images', action='store_true', default=False,
                        help='Skip rendering PNG images and only save clean_waypoints .npy files')
    return parser.parse_args()


def load_numbered_waypoints(waypoints_dir):
    pairs = []
    for fname in os.listdir(waypoints_dir):
        m = re.match(r'^(\d+)_waypoints\.npy$', fname)
        if m:
            pairs.append((int(m.group(1)), os.path.join(waypoints_dir, fname)))
    pairs.sort(key=lambda x: x[0])
    return pairs


@torch.no_grad()
def continue_ddpm_chunk(diffusion, normalizer, obs_chunk_np, t_start, noise_scale=1.0):
    """
    Re-noises a chunk of clean observation estimates `obs_chunk_np` [B, H, obs_dim]
    to `t_start` and runs the original unguided DDPM reverse loop t = t_start..0.
    Returns unnormalized final observations [B, H, obs_dim].
    """
    device = diffusion.betas.device
    B, H, _ = obs_chunk_np.shape
    action_dim = normalizer.action_dim

    obs_norm = normalizer.normalize(obs_chunk_np.astype(np.float32), 'observations')
    act_zero = np.zeros((B, H, action_dim), dtype=np.float32)
    act_norm = normalizer.normalize(act_zero, 'actions')
    x0_norm = np.clip(np.concatenate([act_norm, obs_norm], axis=-1), -1.0, 1.0)
    x0_tensor = torch.tensor(x0_norm, dtype=torch.float32, device=device)

    # Pin each sample's start (0) and goal (H-1) observations
    cond = {
        0: x0_tensor[:, 0, action_dim:].clone(),
        H - 1: x0_tensor[:, H - 1, action_dim:].clone(),
    }

    # Exact forward diffusion q(x_{t_start} | x_0_hat)
    ab_start = diffusion.alphas_cumprod[t_start]
    noise = torch.randn_like(x0_tensor)
    x = (
        torch.sqrt(torch.clamp(ab_start, min=0.0)) * x0_tensor
        + float(noise_scale) * torch.sqrt(torch.clamp(1.0 - ab_start, min=0.0)) * noise
    )
    x = apply_conditioning(x, cond, action_dim)

    # Original unguided DDPM reverse diffusion from t_start down to 0
    progress = utils.Progress(t_start + 1)
    for t_val in reversed(range(0, t_start + 1)):
        timesteps = torch.full((B,), t_val, device=device, dtype=torch.long)
        x = diffusion.p_sample(x, cond, timesteps)
        x = apply_conditioning(x, cond, action_dim)
        progress.update({'t': t_val})
    progress.close()

    final_obs_norm = x[:, :, action_dim:].detach().cpu().numpy()
    final_obs = normalizer.unnormalize(final_obs_norm, 'observations')
    return final_obs


def main():
    args = parse_args()

    if not os.path.isdir(args.waypoints_dir):
        raise FileNotFoundError(f'Input waypoints directory not found: {args.waypoints_dir}')

    pairs = load_numbered_waypoints(args.waypoints_dir)
    if not pairs:
        raise RuntimeError(f'No <id>_waypoints.npy files found in {args.waypoints_dir}')
    if args.max_samples is not None:
        pairs = pairs[: args.max_samples]

    diffusion_loadpath = args.diffusion_loadpath or f'diffusion/H{args.horizon}_T{args.n_diffusion_steps}'
    diffusion_experiment = utils.load_diffusion(
        args.logbase,
        args.dataset,
        diffusion_loadpath,
        epoch=args.diffusion_epoch,
    )

    diffusion = diffusion_experiment.ema
    dataset = diffusion_experiment.dataset
    renderer = diffusion_experiment.renderer

    # Pure original unguided DDPM model, pure Maze2D rendering (no obstacles)
    diffusion.guide = None
    if hasattr(renderer, 'set_obstacles'):
        renderer.set_obstacles([], margin=0.0)

    diffusion.to(args.device)
    diffusion.eval()

    t_start = max(0, min(diffusion.n_timesteps - 1, int(args.t_start)))
    os.makedirs(args.out_waypoints_dir, exist_ok=True)
    if not args.no_images:
        os.makedirs(args.out_images_dir, exist_ok=True)

    if args.seed is not None:
        utils.set_seed(args.seed)

    total = len(pairs)
    chunk_size = max(1, int(args.chunk_size))
    n_chunks = (total + chunk_size - 1) // chunk_size

    print(
        f'[ continue_from_waypoints ] Loaded {total} waypoint files from {args.waypoints_dir}\n'
        f'  t_start={t_start} (DDPM steps={t_start + 1}) | noise_scale={args.noise_scale} | '
        f'chunk_size={chunk_size} ({n_chunks} chunk(s)) | device={args.device}\n'
        f'  out_waypoints: {args.out_waypoints_dir}\n'
        f'  out_images   : {args.out_images_dir if not args.no_images else "(disabled)"}'
    )

    t0_all = time.perf_counter()
    for c_idx in range(n_chunks):
        chunk_pairs = pairs[c_idx * chunk_size : (c_idx + 1) * chunk_size]
        sample_ids = [p[0] for p in chunk_pairs]
        obs_chunk = np.stack([np.load(p[1]) for p in chunk_pairs], axis=0)  # [B, H, 4]

        print(f'\n[ continue_from_waypoints ] Chunk {c_idx + 1}/{n_chunks} (samples {sample_ids[0]}..{sample_ids[-1]}, B={len(sample_ids)})')
        t0_c = time.perf_counter()
        clean_obs_chunk = continue_ddpm_chunk(
            diffusion=diffusion,
            normalizer=dataset.normalizer,
            obs_chunk_np=obs_chunk,
            t_start=t_start,
            noise_scale=args.noise_scale,
        )
        dt_c = time.perf_counter() - t0_c
        print(f'  -> DDPM sampling done in {dt_c:.1f}s; saving waypoints{" and images" if not args.no_images else ""}...')

        for i, sid in enumerate(sample_ids):
            obs = clean_obs_chunk[i]
            np.save(os.path.join(args.out_waypoints_dir, f'{sid}_waypoints.npy'), obs)
            if not args.no_images:
                img = renderer.renders(
                    obs.copy(),
                    title=f'Sample {sid} (Continued DDPM t={t_start}->0)',
                )
                imageio.imsave(os.path.join(args.out_images_dir, f'{sid}.png'), img)

    print(
        f'\n[ continue_from_waypoints ] Completed {total} samples in {time.perf_counter() - t0_all:.1f}s!\n'
        f'  Clean waypoints: {args.out_waypoints_dir}\n'
        f'  Clean images   : {args.out_images_dir}'
    )


if __name__ == '__main__':
    main()
