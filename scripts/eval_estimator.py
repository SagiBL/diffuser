#!/usr/bin/env python3
"""
Evaluate and visualize the intermediate clean sample estimators (x_0_hat)
produced by the original (unguided) Diffuser model at every reverse diffusion step.

At each reverse timestep t = T-1, ..., 0:
    model_out = diffusion.model(x_t, cond, t)
    x_0_hat   = diffusion.predict_start_from_noise(x_t, t=t, noise=model_out)
    (clipped to [-1, 1] if diffusion.clip_denoised is True)

  - When `predict_epsilon=True`, `predict_start_from_noise` computes Tweedie's clean
    estimate: (1 / sqrt(alpha_bar_t)) * x_t - sqrt(1 / alpha_bar_t - 1) * eps_theta(x_t, t).
  - When `predict_epsilon=False` (default for maze2d-large-v1), the model directly
    outputs x_0_hat.

Each intermediate clean sample estimator is rendered on the pure Maze2D map
(without obstacles) and saved under:
    logs/estimator_eval/estimator_eval_<sample_idx>/step_<order:03d>_t<t:03d>.png

Usage:
    # Run 5 samples (default) and save all 256 denoising steps per sample:
    /home/linux/miniconda3/envs/hardflow_backup/bin/python scripts/eval_estimator.py --batch_size 5

    # Run with batch_size=256 and fixed seed=42, but only render specific sample indices:
    /home/linux/miniconda3/envs/hardflow_backup/bin/python scripts/eval_estimator.py \
        --batch_size 256 --seed 42 --sample_indices 0,1,2
"""

import os
import sys
import argparse
import numpy as np

# Ensure headless rendering works cleanly
import matplotlib
matplotlib.use('Agg')
import imageio
import torch
import einops

# Ensure project root is on sys.path when invoked from any directory
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import diffuser.datasets as datasets
import diffuser.utils as utils
from diffuser.models.helpers import apply_conditioning


def parse_args():
    parser = argparse.ArgumentParser(
        description='Save intermediate clean sample estimators (x_0_hat) from original Diffuser as plan images.'
    )
    parser.add_argument('--dataset', type=str, default='maze2d-large-v1',
                        help='D4RL Maze2D dataset name (default: maze2d-large-v1)')
    parser.add_argument('--logbase', type=str, default='logs',
                        help='Base directory containing trained diffusion checkpoints (default: logs)')
    parser.add_argument('--horizon', type=int, default=384,
                        help='Planning horizon H (default: 384)')
    parser.add_argument('--n_diffusion_steps', type=int, default=256,
                        help='Number of diffusion timesteps T (default: 256)')
    parser.add_argument('--diffusion_loadpath', type=str, default=None,
                        help='Relative checkpoint path under logbase/dataset (default: diffusion/H{horizon}_T{n_diffusion_steps})')
    parser.add_argument('--diffusion_epoch', type=str, default='latest',
                        help='Checkpoint epoch to load (default: latest)')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Torch device (default: cpu)')
    parser.add_argument('--batch_size', type=int, default=5,
                        help='Number of trajectory samples to generate (default: 5)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducible sampling (default: 42)')
    parser.add_argument('--start', type=str, default='(1.0, 7.9)',
                        help='Start position tuple (y, x) or "None" for random env.reset() (default: "(1.0, 7.9)")')
    parser.add_argument('--conditional', action='store_true', default=False,
                        help='If set, reset target via env.set_target()')
    parser.add_argument('--save_dir', type=str, default='logs/estimator_eval',
                        help='Root folder for saved estimator outputs (default: logs/estimator_eval)')
    parser.add_argument('--step_stride', type=int, default=1,
                        help='Save every N-th denoising step; 1 saves all 256 steps (default: 1)')
    parser.add_argument('--highlight_step', type=int, default=64,
                        help='Also collect this denoising step (0-indexed from noise) from all samples into <save_dir>/step_<N>/ (default: 64; set -1 to disable)')
    parser.add_argument('--sample_indices', type=str, default=None,
                        help='Optional comma-separated sample indices to render (e.g. "0,1,2"). Defaults to all samples in batch.')
    parser.add_argument('--save_npy', action='store_true', default=False,
                        help='Also save the unnormalized x_0_hat sequence as x0_estimators.npy in each sample folder.')
    return parser.parse_args()


def format_conditions(normalizer, conditions, batch_size, device):
    conditions = utils.apply_dict(normalizer.normalize, conditions, 'observations')
    conditions = utils.to_torch(conditions, dtype=torch.float32, device=device)
    conditions = utils.apply_dict(einops.repeat, conditions, 'd -> repeat d', repeat=batch_size)
    return conditions


@torch.no_grad()
def sample_with_clean_estimators(diffusion, cond, batch_size, step_stride=1, highlight_step=64):
    """
    Runs the exact original (unguided) reverse diffusion loop and collects
    the clean sample estimator x_0_hat at every saved timestep t = T-1, ..., 0.

    Returns:
        x_final: torch.Tensor [batch_size, horizon, transition_dim]
        estimators: list of (step_order, t_val, x_recon_np) where x_recon_np has
                    shape [batch_size, horizon, transition_dim] in normalized space.
    """
    device = diffusion.betas.device
    shape = (batch_size, diffusion.horizon, diffusion.transition_dim)

    x = torch.randn(shape, device=device)
    x = apply_conditioning(x, cond, diffusion.action_dim)

    estimators = []
    progress = utils.Progress(diffusion.n_timesteps)
    n_timesteps = diffusion.n_timesteps

    for step_order, t_val in enumerate(reversed(range(0, n_timesteps))):
        timesteps = torch.full((batch_size,), t_val, device=device, dtype=torch.long)

        # Clean sample estimator x_0_hat at timestep t_val
        model_out = diffusion.model(x, cond, timesteps)
        x_recon = diffusion.predict_start_from_noise(x, t=timesteps, noise=model_out)
        if diffusion.clip_denoised:
            x_recon = x_recon.clamp(-1.0, 1.0)

        if step_order % step_stride == 0 or t_val == 0 or step_order == highlight_step:
            x_recon_cond = apply_conditioning(x_recon.clone(), cond, diffusion.action_dim)
            estimators.append((step_order, t_val, x_recon_cond.detach().cpu().numpy().copy()))

        # Standard reverse diffusion step q(x_{t-1} | x_t, x_0_hat)
        model_mean, _, model_log_variance = diffusion.q_posterior(
            x_start=x_recon, x_t=x, t=timesteps
        )
        noise = torch.randn_like(x)
        nonzero_mask = (1 - (timesteps == 0).float()).reshape(batch_size, *((1,) * (len(x.shape) - 1)))
        x = model_mean + nonzero_mask * (0.5 * model_log_variance).exp() * noise
        x = apply_conditioning(x, cond, diffusion.action_dim)

        progress.update({'t': t_val})

    progress.close()
    return x, estimators


def main():
    args = parse_args()

    diffusion_loadpath = args.diffusion_loadpath or f'diffusion/H{args.horizon}_T{args.n_diffusion_steps}'

    # Load environment and trained diffusion model
    env = datasets.load_environment(args.dataset)
    diffusion_experiment = utils.load_diffusion(
        args.logbase,
        args.dataset,
        diffusion_loadpath,
        epoch=args.diffusion_epoch,
    )

    diffusion = diffusion_experiment.ema
    dataset = diffusion_experiment.dataset
    renderer = diffusion_experiment.renderer

    # Ensure pure original model (no guidance, no obstacles drawn)
    diffusion.guide = None
    if hasattr(renderer, 'set_obstacles'):
        renderer.set_obstacles([], margin=0.0)

    diffusion.to(args.device)
    diffusion.eval()

    # Setup start & goal conditioning identically to scripts/plan_maze2d.py
    observation = env.reset()
    if args.start is not None and args.start != 'None':
        start = eval(args.start)
        start_pos = np.array(start[:2])
        start_vel = np.array(start[2:]) if len(start) > 2 else np.zeros(2)
        start_state = np.concatenate([start_pos, start_vel])
        utils.set_state(env, start_state)
        observation = env.state_vector().copy()

    if args.conditional:
        env.set_target()

    target = env._target
    raw_cond = {
        0: observation,
        diffusion.horizon - 1: np.array([*target, 0, 0]),
    }

    cond = format_conditions(dataset.normalizer, raw_cond, args.batch_size, diffusion.betas.device)

    # Determine which sample indices to render
    if args.sample_indices is not None:
        selected_indices = [int(s.strip()) for s in args.sample_indices.split(',') if s.strip()]
        for idx in selected_indices:
            if idx < 0 or idx >= args.batch_size:
                raise ValueError(f'Sample index {idx} out of range for batch_size={args.batch_size}')
    else:
        selected_indices = list(range(args.batch_size))

    print(
        f'[ eval_estimator ] Running original Diffuser | dataset={args.dataset} | '
        f'predict_epsilon={diffusion.predict_epsilon} | batch_size={args.batch_size} | '
        f'seed={args.seed} | steps={diffusion.n_timesteps} | stride={args.step_stride}'
    )

    # Fix seed right before sampling so sample i matches run_all_experiments.sh
    if args.seed is not None:
        utils.set_seed(args.seed)

    _, estimators = sample_with_clean_estimators(
        diffusion=diffusion,
        cond=cond,
        batch_size=args.batch_size,
        step_stride=max(1, int(args.step_stride)),
        highlight_step=args.highlight_step,
    )

    action_dim = dataset.normalizer.action_dim
    os.makedirs(args.save_dir, exist_ok=True)
    highlight_dir = None
    if args.highlight_step is not None and args.highlight_step >= 0:
        highlight_dir = os.path.join(args.save_dir, f'step_{args.highlight_step}')
        os.makedirs(highlight_dir, exist_ok=True)

    print(
        f'[ eval_estimator ] Rendering {len(estimators)} intermediate estimator images '
        f'for {len(selected_indices)} sample(s) into {args.save_dir}...'
    )

    for sample_idx in selected_indices:
        sample_dir = os.path.join(args.save_dir, f'estimator_eval_{sample_idx}')
        os.makedirs(sample_dir, exist_ok=True)

        unnorm_obs_list = []
        for step_order, t_val, x_recon_np in estimators:
            norm_obs = x_recon_np[sample_idx, :, action_dim:]  # [H, obs_dim]
            obs = dataset.normalizer.unnormalize(norm_obs, 'observations')

            if args.save_npy:
                unnorm_obs_list.append(obs)

            img = renderer.renders(
                obs.copy(),
                title=f'Sample {sample_idx} | t={t_val} ({step_order + 1}/{diffusion.n_timesteps})',
            )
            out_path = os.path.join(sample_dir, f'step_{step_order:03d}_t{t_val:03d}.png')
            imageio.imsave(out_path, img)

            if highlight_dir is not None and step_order == args.highlight_step:
                hl_path = os.path.join(
                    highlight_dir,
                    f'estimator_eval_{sample_idx}_step_{step_order:03d}_t{t_val:03d}.png',
                )
                imageio.imsave(hl_path, img)

        if args.save_npy:
            np.save(os.path.join(sample_dir, 'x0_estimators.npy'), np.stack(unnorm_obs_list, axis=0))

        print(f'  -> Saved {len(estimators)} images to {sample_dir}')

    print('[ eval_estimator ] Done!')


if __name__ == '__main__':
    main()
