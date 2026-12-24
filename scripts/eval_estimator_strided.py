#!/usr/bin/env python3
"""
Training-free strided / fast sampling evaluation for the original (unguided) Diffuser model.

Supports multiple advanced ODE/SDE solvers, non-uniform timestep schedules, and
inpainting-specific RePaint harmonization — all with ZERO retraining:

Solvers (--solver):
  - dpmpp_2m     : DPM-Solver++ (2M) 2nd-order multistep ODE solver for x0-prediction (1 NFE/step) [default]
  - dpmpp_2m_sde : DPM-Solver++ (2M) SDE with controllable stochasticity --eta (1 NFE/step)
  - unipc        : UniPC (2nd-order Predictor + free retroactive Corrector, 1 NFE/step)
  - ddim         : Generalized DDIM (1st-order ODE when --eta 0.0, 1 NFE/step)
  - heun         : EDM 2nd-order Heun predictor-corrector ODE solver (2 NFE/step)
  - ddpm         : Exact strided DDPM posterior (1st-order stochastic, --eta 1.0, 1 NFE/step)

Timestep Schedules (--schedule):
  - logsnr       : Uniform spacing in log-SNR lambda_t (fixes cosine-256 start/end cliffs) [default]
  - karras       : Karras sigma^(1/rho) spacing (--karras_rho, default 7.0)
  - hybrid       : Chebyshev / cosine-in-index spacing (dense at both top & bottom, wide middle)
  - quadratic    : Quadratic spacing (denser near t=0)
  - uniform      : Uniform integer strides (e.g. 255, 239, 223, ..., 15, 0)

Inpainting Harmonization (--repaint_steps):
  - Optional RePaint / time-travel jumps inside [--repaint_min_t, --repaint_max_t] to harmonize
    hard-pinned start/goal endpoints across the 384-step horizon in few steps.

Outputs match the folder structure of logs/estimator_eval:
    <save_dir>/estimator_eval_<sample_idx>/step_<elapsed:03d>_t<t:03d>.png
    <save_dir>/step_64/estimator_eval_<sample_idx>_step_<elapsed:03d>_t<t:03d>.png

Usage examples:
    # 1) Recommended 17-step drop-in (DPM-Solver++ 2M + log-SNR schedule):
    python scripts/eval_estimator_strided.py --batch_size 10 --n_steps 17 --solver dpmpp_2m --schedule logsnr

    # 2) Ultra-few-step UniPC (17 steps, 1 NFE/step):
    python scripts/eval_estimator_strided.py --batch_size 10 --n_steps 17 --solver unipc --schedule logsnr

    # 3) DPM-Solver++ 2M + RePaint harmonization for Maze2D inpainting:
    python scripts/eval_estimator_strided.py --batch_size 10 --n_steps 17 --solver dpmpp_2m --schedule logsnr --repaint_steps 1

    # 4) Deterministic DDIM on uniform stride-16:
    python scripts/eval_estimator_strided.py --batch_size 10 --diffusion_stride 16 --solver ddim --schedule uniform --eta 0.0

    # 5) 2nd-order EDM Heun + Karras schedule:
    python scripts/eval_estimator_strided.py --batch_size 10 --n_steps 17 --solver heun --schedule karras
"""

import os
import sys
import math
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
        description='Training-free strided / fast diffusion sampling for original Diffuser.'
    )
    parser.add_argument('--dataset', type=str, default='maze2d-large-v1',
                        help='D4RL Maze2D dataset name (default: maze2d-large-v1)')
    parser.add_argument('--logbase', type=str, default='logs',
                        help='Base directory containing trained diffusion checkpoints (default: logs)')
    parser.add_argument('--horizon', type=int, default=384,
                        help='Planning horizon H (default: 384)')
    parser.add_argument('--n_diffusion_steps', type=int, default=256,
                        help='Number of trained diffusion timesteps T (default: 256)')
    parser.add_argument('--diffusion_loadpath', type=str, default=None,
                        help='Relative checkpoint path under logbase/dataset (default: diffusion/H{horizon}_T{n_diffusion_steps})')
    parser.add_argument('--diffusion_epoch', type=str, default='latest',
                        help='Checkpoint epoch to load (default: latest)')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Torch device (default: cpu)')
    parser.add_argument('--batch_size', type=int, default=10,
                        help='Number of trajectory samples to generate (default: 10)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducible sampling (default: 42)')
    parser.add_argument('--start', type=str, default='(1.0, 7.9)',
                        help='Start position tuple (y, x) or "None" for random env.reset() (default: "(1.0, 7.9)")')
    parser.add_argument('--conditional', action='store_true', default=False,
                        help='If set, reset target via env.set_target()')
    parser.add_argument('--save_dir', type=str, default='logs/estimator_eval_strided',
                        help='Root folder for saved strided estimator outputs (default: logs/estimator_eval_strided)')

    # Solver & schedule options
    parser.add_argument('--solver', type=str, default='dpmpp_2m',
                        choices=['ddpm', 'ddim', 'dpmpp_2m', 'dpmpp_2m_sde', 'unipc', 'heun'],
                        help='Fast sampling solver (default: dpmpp_2m)')
    parser.add_argument('--schedule', type=str, default='logsnr',
                        choices=['uniform', 'logsnr', 'karras', 'quadratic', 'hybrid'],
                        help='Timestep spacing schedule (default: logsnr)')
    parser.add_argument('--diffusion_stride', type=int, default=16,
                        help='Uniform stride (used directly for --schedule uniform, or to derive --n_steps if --n_steps is unset; default: 16 -> 17 steps)')
    parser.add_argument('--n_steps', type=int, default=None,
                        help='Explicit number of strided timesteps to evaluate (overrides --diffusion_stride when set)')
    parser.add_argument('--eta', type=float, default=None,
                        help='Stochasticity parameter (defaults: ddpm=1.0, ddim=0.0, dpmpp_2m_sde=0.35)')
    parser.add_argument('--skip_t255', action='store_true', default=False,
                        help='Start at t=T-2 (t=254) instead of t=255 to avoid the cosine beta[255]=0.999 cliff')
    parser.add_argument('--karras_rho', type=float, default=7.0,
                        help='Exponent rho for Karras sigma schedule (default: 7.0)')
    parser.add_argument('--custom_timesteps', type=str, default=None,
                        help='Optional comma-separated descending integer timesteps (e.g. from calibrate_ays.py: "255,253,240,190,120,55,20,10")')
    parser.add_argument('--ays_json', type=str, default=None,
                        help='Optional path to logs/ays_calibration/best_config.json to auto-load the recommended AYS solver & timesteps')

    # Initialization options (random noise vs SDEdit straight-line warm start)
    parser.add_argument('--init_method', type=str, default='noise',
                        choices=['noise', 'line'],
                        help='Initialization method: "noise" (standard Gaussian x_T) or "line" (straight-line start->goal interpolation via SDEdit) (default: noise)')
    parser.add_argument('--warm_start_t', type=int, default=None,
                        help='Starting diffusion timestep t_start for --init_method line (default: 180 when init_method=line; range 1..255)')
    parser.add_argument('--warm_start_noise_scale', type=float, default=1.0,
                        help='Noise scale for SDEdit forward-noising q(x_{t_start}|x_line): 1.0=exact SDEdit, 0.0=unnoised straight line (default: 1.0)')

    # Inpainting harmonization (RePaint / time-travel)
    parser.add_argument('--repaint_steps', type=int, default=0,
                        help='Number of RePaint re-noise/re-denoise harmonization loops per step inside [repaint_min_t, repaint_max_t] (default: 0)')
    parser.add_argument('--repaint_min_t', type=int, default=120,
                        help='Minimum timestep t for RePaint harmonization window (default: 120)')
    parser.add_argument('--repaint_max_t', type=int, default=245,
                        help='Maximum timestep t for RePaint harmonization window (default: 245)')

    # Output selection
    parser.add_argument('--highlight_step', type=int, default=77,
                        help='Target elapsed step N (t=T-1-N, default 77 -> t=178) saved into <save_dir>/step_<N>/ and <save_dir>/step_<N>_waypoints/')
    parser.add_argument('--save_all_steps', action='store_true', default=False,
                        help='If set, also render and save ALL intermediate steps into per-sample estimator_eval_<id>/ folders. By default, only saves the highlight step image and waypoints.')
    parser.add_argument('--sample_indices', type=str, default=None,
                        help='Optional comma-separated sample indices to render (e.g. "0,1,2"). Defaults to all samples in batch.')
    parser.add_argument('--save_npy', action='store_true', default=False,
                        help='When --save_all_steps is set, also save full x0_estimators.npy in each sample folder.')
    parser.add_argument('--highlight_npy_only', action='store_true', default=False,
                        help='Fast mode: skip PNG rendering and only save {sample_idx}_waypoints.npy into <save_dir>/step_<highlight_step>_waypoints/.')
    return parser.parse_args()


def format_conditions(normalizer, conditions, batch_size, device):
    conditions = utils.apply_dict(normalizer.normalize, conditions, 'observations')
    conditions = utils.to_torch(conditions, dtype=torch.float32, device=device)
    conditions = utils.apply_dict(einops.repeat, conditions, 'd -> repeat d', repeat=batch_size)
    return conditions


def build_straight_line_init(normalizer, raw_cond, horizon, batch_size, device):
    """
    Build a cheap straight-line interpolation trajectory from start (raw_cond[0])
    to goal (raw_cond[horizon - 1]) in normalized transition space [batch_size, horizon, transition_dim].
    """
    start_obs = np.asarray(raw_cond[0], dtype=np.float32)
    goal_obs = np.asarray(raw_cond[horizon - 1], dtype=np.float32)

    alphas = np.linspace(0.0, 1.0, horizon, dtype=np.float32)[:, None]  # [H, 1]
    obs_line = (1.0 - alphas) * start_obs[None, :] + alphas * goal_obs[None, :]  # [H, obs_dim]
    act_zero = np.zeros((horizon, normalizer.action_dim), dtype=np.float32)

    obs_norm = normalizer.normalize(obs_line, 'observations')
    act_norm = normalizer.normalize(act_zero, 'actions')
    traj_norm = np.concatenate([act_norm, obs_norm], axis=-1)  # [H, transition_dim]
    traj_norm = np.clip(traj_norm, -1.0, 1.0)

    x_init = torch.tensor(traj_norm, dtype=torch.float32, device=device).unsqueeze(0)
    x_init = x_init.repeat(batch_size, 1, 1)
    return x_init


def _dedup_descending(raw_ts, n_steps, t_max):
    """Ensure strictly descending unique integers in [0, t_max], anchored at t_max and 0."""
    seen = set()
    res = []
    for t in raw_ts:
        ti = max(0, min(t_max, int(round(t))))
        if ti not in seen:
            seen.add(ti)
            res.append(ti)
    res.sort(reverse=True)
    if not res or res[0] != t_max:
        res = [t_max] + [t for t in res if t != t_max]
    if res[-1] != 0:
        res = [t for t in res if t != 0] + [0]

    # If snapping collapsed duplicates, greedily split the largest integer gaps
    while len(res) < n_steps:
        best_gap = -1
        best_idx = -1
        for i in range(len(res) - 1):
            gap = res[i] - res[i + 1]
            if gap > best_gap:
                best_gap = gap
                best_idx = i
        if best_gap <= 1:
            break
        mid = (res[best_idx] + res[best_idx + 1]) // 2
        res.insert(best_idx + 1, mid)

    return res[:n_steps]


def build_timestep_schedule(alphas_cumprod, schedule='logsnr', n_steps=None, diffusion_stride=16, skip_t255=False, karras_rho=7.0, t_start=None):
    """
    Build a descending integer timestep schedule in [0, t_max].
    """
    T = len(alphas_cumprod)
    if t_start is not None:
        t_max = max(1, min(T - 1, int(t_start)))
    else:
        t_max = (T - 2) if skip_t255 else (T - 1)

    if n_steps is None:
        base_uniform = list(range(t_max, 0, -max(1, int(diffusion_stride))))
        if not base_uniform or base_uniform[-1] != 0:
            base_uniform.append(0)
        if schedule == 'uniform':
            return base_uniform
        n_steps = len(base_uniform)

    n_steps = max(2, min(t_max + 1, int(n_steps)))

    abar = [float(alphas_cumprod[t].item()) for t in range(T)]
    logsnr = [0.5 * math.log(max(a, 1e-12) / max(1.0 - a, 1e-12)) for a in abar]
    sigmas = [math.sqrt(max(1.0 - a, 1e-12) / max(a, 1e-12)) for a in abar]

    if schedule == 'uniform':
        raw = [t_max * (1.0 - i / (n_steps - 1)) for i in range(n_steps)]
        return _dedup_descending(raw, n_steps, t_max=t_max)

    elif schedule == 'logsnr':
        # If starting at t=T-1 (beta[255]=0.999 cliff), anchor T-1 and interpolate smoothly from T-2 down to 0
        if t_max == T - 1 and n_steps >= 3:
            lam_hi = logsnr[T - 2]
            lam_lo = logsnr[0]
            targets = [lam_hi + (lam_lo - lam_hi) * (i / (n_steps - 2)) for i in range(n_steps - 1)]
            snapped = [T - 1] + [min(range(T - 1), key=lambda t: abs(logsnr[t] - tl)) for tl in targets]
        else:
            lam_hi = logsnr[t_max]
            lam_lo = logsnr[0]
            targets = [lam_hi + (lam_lo - lam_hi) * (i / (n_steps - 1)) for i in range(n_steps)]
            snapped = [min(range(t_max + 1), key=lambda t: abs(logsnr[t] - tl)) for tl in targets]
        return _dedup_descending(snapped, n_steps, t_max=t_max)

    elif schedule == 'karras':
        inv_r = 1.0 / float(karras_rho)
        s_min = sigmas[0]
        if t_max == T - 1 and n_steps >= 3:
            s_max = sigmas[T - 2]
            s_targets = [
                (s_max ** inv_r + (i / (n_steps - 2)) * (s_min ** inv_r - s_max ** inv_r)) ** karras_rho
                for i in range(n_steps - 1)
            ]
            snapped = [T - 1] + [min(range(T - 1), key=lambda t: abs(sigmas[t] - st)) for st in s_targets]
        else:
            s_max = sigmas[t_max]
            s_targets = [
                (s_max ** inv_r + (i / (n_steps - 1)) * (s_min ** inv_r - s_max ** inv_r)) ** karras_rho
                for i in range(n_steps)
            ]
            snapped = [min(range(t_max + 1), key=lambda t: abs(sigmas[t] - st)) for st in s_targets]
        return _dedup_descending(snapped, n_steps, t_max=t_max)

    elif schedule == 'quadratic':
        raw = [t_max * ((1.0 - i / (n_steps - 1)) ** 2) for i in range(n_steps)]
        return _dedup_descending(raw, n_steps, t_max=t_max)

    elif schedule == 'hybrid':
        # Chebyshev / cosine-in-index nodes: dense warmup at top, wide middle, fine polish at bottom
        raw = [t_max * 0.5 * (1.0 + math.cos(math.pi * i / (n_steps - 1))) for i in range(n_steps)]
        return _dedup_descending(raw, n_steps, t_max=t_max)

    else:
        raise ValueError(f'Unknown schedule: {schedule}')


def _predict_x0(diffusion, x, cond, t_val):
    """Evaluate the U-Net once and return clipped, endpoint-conditioned clean estimate x_0_hat."""
    batch_size = x.shape[0]
    t_tensor = torch.full((batch_size,), t_val, device=x.device, dtype=torch.long)
    model_out = diffusion.model(x, cond, t_tensor)
    x_recon = diffusion.predict_start_from_noise(x, t=t_tensor, noise=model_out)
    if diffusion.clip_denoised:
        x_recon = x_recon.clamp(-1.0, 1.0)
    x_recon = apply_conditioning(x_recon.clone(), cond, diffusion.action_dim)
    return x_recon


def _alpha_sigma_lambda(diffusion, t_val):
    """Return (alpha_bar, alpha=sqrt(alpha_bar), sigma=sqrt(1-alpha_bar), lambda=log(alpha/sigma))."""
    ab = diffusion.alphas_cumprod[t_val]
    alpha = torch.sqrt(torch.clamp(ab, min=1e-12))
    sigma = torch.sqrt(torch.clamp(1.0 - ab, min=1e-12))
    lam = torch.log(alpha) - torch.log(sigma)
    return ab, alpha, sigma, lam


def _ddpm_step(diffusion, x, x_recon, t_val, t_prev):
    ab_t = diffusion.alphas_cumprod[t_val]
    ab_prev = diffusion.alphas_cumprod[t_prev]
    alpha_step = ab_t / ab_prev
    beta_step = 1.0 - alpha_step
    posterior_var = beta_step * (1.0 - ab_prev) / (1.0 - ab_t)
    posterior_std = torch.sqrt(torch.clamp(posterior_var, min=1e-20))
    coef1 = beta_step * torch.sqrt(ab_prev) / (1.0 - ab_t)
    coef2 = (1.0 - ab_prev) * torch.sqrt(alpha_step) / (1.0 - ab_t)
    mean = coef1 * x_recon + coef2 * x
    return mean + posterior_std * torch.randn_like(x)


def _ddim_step(diffusion, x, x_recon, t_val, t_prev, eta=0.0):
    ab_t, alpha_t, sigma_t, _ = _alpha_sigma_lambda(diffusion, t_val)
    ab_prev, alpha_prev, sigma_prev, _ = _alpha_sigma_lambda(diffusion, t_prev)
    eps_hat = (x - alpha_t * x_recon) / sigma_t
    beta_step = 1.0 - (ab_t / ab_prev)
    sigma_stoch = eta * torch.sqrt(torch.clamp(((1.0 - ab_prev) / (1.0 - ab_t)) * beta_step, min=0.0))
    dir_xt = torch.sqrt(torch.clamp(1.0 - ab_prev - sigma_stoch ** 2, min=0.0)) * eps_hat
    noise = torch.randn_like(x) if eta > 0.0 else 0.0
    return alpha_prev * x_recon + dir_xt + sigma_stoch * noise


def _dpmpp_2m_step(diffusion, x, x_recon, prev_x_recon, t_val, t_prev, prev_h, gamma_sde=0.0):
    """
    DPM-Solver++ (2M) data-prediction step (Lu et al., 2022).
      - gamma_sde = 0.0 : exact 2nd-order DPM-Solver++ (2M) ODE
      - gamma_sde > 0.0 : exact 2nd-order DPM-Solver++ (2M) SDE (gamma_sde=1.0 is full SDE)
    """
    _, alpha_t, sigma_t, lam_t = _alpha_sigma_lambda(diffusion, t_val)
    _, alpha_prev, sigma_prev, lam_prev = _alpha_sigma_lambda(diffusion, t_prev)
    h = lam_prev - lam_t  # positive log-SNR increment

    # Use 1st-order on the very first step, right after a RePaint reset, or out of the t=255 cliff
    if prev_x_recon is None or prev_h is None or alpha_t.item() < 1e-3:
        D = x_recon
    else:
        r = torch.clamp(prev_h / torch.clamp(h, min=1e-6), min=0.5)
        D = (1.0 + 1.0 / (2.0 * r)) * x_recon - (1.0 / (2.0 * r)) * prev_x_recon

    if gamma_sde <= 0.0:
        x_next = (sigma_prev / sigma_t) * x - alpha_prev * torch.expm1(-h) * D
    else:
        x_next = (
            (sigma_prev / sigma_t) * torch.exp(-gamma_sde * h) * x
            - alpha_prev * torch.expm1(-(1.0 + gamma_sde) * h) * D
            + sigma_prev * torch.sqrt(torch.clamp(-torch.expm1(-2.0 * gamma_sde * h), min=0.0)) * torch.randn_like(x)
        )
    return x_next, h


def _unipc_correct(diffusion, x_prev_state, prev_x_recon, curr_x_recon, t_prev_outer, t_curr):
    """
    Free retroactive UniC-2 corrector (Zhao et al., NeurIPS 2023):
    Refines x_{t_curr} using the newly evaluated curr_x_recon without any extra U-Net call.
    """
    _, _, sigma_prev_outer, lam_prev_outer = _alpha_sigma_lambda(diffusion, t_prev_outer)
    _, alpha_curr, sigma_curr, lam_curr = _alpha_sigma_lambda(diffusion, t_curr)
    h = lam_curr - lam_prev_outer  # > 0
    # Exact integral weight for linear data-prediction correction in log-SNR: 1 - (1 - e^{-h}) / h
    b1 = 1.0 - (-torch.expm1(-h)) / torch.clamp(h, min=1e-6)
    x_corr = (
        (sigma_curr / sigma_prev_outer) * x_prev_state
        - alpha_curr * torch.expm1(-h) * prev_x_recon
        + alpha_curr * b1 * (curr_x_recon - prev_x_recon)
    )
    return x_corr


def _heun_step(diffusion, x, x_recon, cond, t_val, t_prev):
    """
    EDM 2nd-order Heun step in VP coordinates (Karras et al., NeurIPS 2022).
    Falls back to 1st-order DDIM when t_val is near zero-SNR (alpha_t < 0.01) or t_prev == 0.
    Returns (x_next, extra_nfe).
    """
    _, alpha_t, sigma_t, _ = _alpha_sigma_lambda(diffusion, t_val)
    _, alpha_prev, sigma_prev, _ = _alpha_sigma_lambda(diffusion, t_prev)

    # 1st-order Euler/DDIM proposal
    eps_1 = (x - alpha_t * x_recon) / sigma_t
    x_euler = alpha_prev * x_recon + sigma_prev * eps_1
    x_euler = apply_conditioning(x_euler, cond, diffusion.action_dim)

    # Avoid 2nd-order division amplification at near-zero SNR (t=255/254) or zero noise
    if alpha_t.item() < 0.01 or sigma_prev.item() < 1e-6:
        return x_euler, 0

    # Evaluate U-Net at proposed x_euler to get 2nd slope
    x_recon_2 = _predict_x0(diffusion, x_euler, cond, t_prev)
    eps_2 = (x_euler - alpha_prev * x_recon_2) / sigma_prev

    # Exact VP-Heun average in scaled variable x_tilde = x / alpha
    ratio_alpha = alpha_prev / alpha_t
    x_next = ratio_alpha * x + 0.5 * (sigma_prev - ratio_alpha * sigma_t) * (eps_1 + eps_2)
    return x_next, 1


def _repaint_renoise(diffusion, x_next, t_prev, t_val):
    """Exact forward diffusion jump q(x_{t_val} | x_{t_prev}) for RePaint harmonization."""
    ab_t = diffusion.alphas_cumprod[t_val]
    ab_prev = diffusion.alphas_cumprod[t_prev]
    alpha_step = torch.clamp(ab_t / ab_prev, min=1e-12, max=1.0)
    return torch.sqrt(alpha_step) * x_next + torch.sqrt(torch.clamp(1.0 - alpha_step, min=0.0)) * torch.randn_like(x_next)


@torch.no_grad()
def strided_sample_with_clean_estimators(
    diffusion,
    cond,
    batch_size,
    timesteps_seq,
    solver='dpmpp_2m',
    eta=None,
    repaint_steps=0,
    repaint_min_t=120,
    repaint_max_t=245,
    x_init=None,
    warm_start_noise_scale=1.0,
):
    """
    Runs training-free strided reverse diffusion on the original (unguided) model
    and collects the conditioned clean sample estimator x_0_hat at every timestep.

    If `x_init` is provided (e.g. straight-line start->goal interpolation), initializes
    x_{t_start} via SDEdit forward-noising:
        x = sqrt(alpha_bar_{t_start}) * x_init + warm_start_noise_scale * sqrt(1 - alpha_bar_{t_start}) * noise

    Returns:
        x_final: torch.Tensor [batch_size, horizon, transition_dim]
        estimators: list of (strided_idx, elapsed_step, t_val, x_recon_np)
        total_nfe: int (total U-Net forward evaluations)
    """
    device = diffusion.betas.device
    shape = (batch_size, diffusion.horizon, diffusion.transition_dim)
    n_timesteps = diffusion.n_timesteps

    if eta is None:
        if solver == 'ddpm':
            eta = 1.0
        elif solver == 'dpmpp_2m_sde':
            eta = 0.35
        else:
            eta = 0.0

    if x_init is not None:
        t_start = timesteps_seq[0]
        ab_start = diffusion.alphas_cumprod[t_start]
        noise = torch.randn(shape, device=device)
        x = (
            torch.sqrt(torch.clamp(ab_start, min=0.0)) * x_init
            + float(warm_start_noise_scale) * torch.sqrt(torch.clamp(1.0 - ab_start, min=0.0)) * noise
        )
    else:
        x = torch.randn(shape, device=device)
    x = apply_conditioning(x, cond, diffusion.action_dim)

    estimators = []
    total_nfe = 0

    # Multistep solver history
    prev_x_recon = None
    prev_h = None
    prev_x_state = None
    prev_t_outer = None

    progress = utils.Progress(len(timesteps_seq))

    for strided_idx, t_val in enumerate(timesteps_seq):
        elapsed_step = (n_timesteps - 1) - t_val

        # Predict clean sample estimator x_0_hat at timestep t_val
        x_recon = _predict_x0(diffusion, x, cond, t_val)
        total_nfe += 1

        # UniPC free retroactive corrector: refine current state x before taking next step
        if solver == 'unipc' and prev_x_state is not None and prev_x_recon is not None and t_val > 0:
            x = _unipc_correct(diffusion, prev_x_state, prev_x_recon, x_recon, prev_t_outer, t_val)
            x = apply_conditioning(x, cond, diffusion.action_dim)

        estimators.append((strided_idx, elapsed_step, t_val, x_recon.detach().cpu().numpy().copy()))

        # Final step (t = 0): output clean estimate directly
        if strided_idx == len(timesteps_seq) - 1:
            x = x_recon
            progress.update({'t': t_val})
            break

        t_prev = timesteps_seq[strided_idx + 1]
        x_before_step = x.clone()

        def _take_step(x_in, x0_in, p_x0, p_h):
            extra = 0
            new_h = None
            if solver == 'ddpm':
                x_out = _ddpm_step(diffusion, x_in, x0_in, t_val, t_prev)
            elif solver == 'ddim':
                x_out = _ddim_step(diffusion, x_in, x0_in, t_val, t_prev, eta=eta)
            elif solver in ('dpmpp_2m', 'unipc'):
                x_out, new_h = _dpmpp_2m_step(diffusion, x_in, x0_in, p_x0, t_val, t_prev, p_h, gamma_sde=0.0)
            elif solver == 'dpmpp_2m_sde':
                x_out, new_h = _dpmpp_2m_step(diffusion, x_in, x0_in, p_x0, t_val, t_prev, p_h, gamma_sde=eta)
            elif solver == 'heun':
                x_out, extra = _heun_step(diffusion, x_in, x0_in, cond, t_val, t_prev)
            else:
                raise ValueError(f'Unknown solver: {solver}')
            x_out = apply_conditioning(x_out, cond, diffusion.action_dim)
            return x_out, new_h, extra

        x, curr_h, extra_nfe = _take_step(x, x_recon, prev_x_recon, prev_h)
        total_nfe += extra_nfe

        # Optional RePaint / time-travel harmonization for hard-inpainting endpoints
        did_repaint = False
        if repaint_steps > 0 and repaint_min_t <= t_val <= repaint_max_t:
            did_repaint = True
            for _ in range(repaint_steps):
                x_re = _repaint_renoise(diffusion, x, t_prev, t_val)
                x_re = apply_conditioning(x_re, cond, diffusion.action_dim)
                x_recon_re = _predict_x0(diffusion, x_re, cond, t_val)
                total_nfe += 1
                # Use fresh 1st-order step after re-noising so multistep history is clean
                x, curr_h, extra_nfe = _take_step(x_re, x_recon_re, None, None)
                total_nfe += extra_nfe
                x_recon = x_recon_re
                x_before_step = x_re
            # Update saved estimator snapshot at this step with harmonized x_recon
            estimators[-1] = (strided_idx, elapsed_step, t_val, x_recon.detach().cpu().numpy().copy())

        # Update multistep buffers (reset history if RePaint jumped the trajectory)
        if did_repaint:
            prev_x_recon = None
            prev_h = None
            prev_x_state = None
            prev_t_outer = None
        else:
            prev_x_recon = x_recon
            prev_h = curr_h
            prev_x_state = x_before_step
            prev_t_outer = t_val

        progress.update({'t': t_val})

    progress.close()
    return x, estimators, total_nfe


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

    # Setup start & goal conditioning identically to scripts/eval_estimator.py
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

    # Optional: load recommended AYS solver & timesteps directly from best_config.json
    custom_ts = None
    if args.ays_json is not None:
        import json
        ays_data = json.load(open(args.ays_json, 'r'))
        rec = ays_data.get('recommended_knee', ays_data)
        args.solver = rec['solver']
        custom_ts = [int(t) for t in rec['timesteps']]
        print(f'[ eval_estimator_strided ] Loaded AYS config from {args.ays_json}: solver={args.solver}, timesteps={custom_ts}')
    elif args.custom_timesteps is not None:
        custom_ts = [int(t.strip()) for t in args.custom_timesteps.split(',') if t.strip()]

    # Configure initialization (standard Gaussian noise vs SDEdit straight-line warm start)
    x_init = None
    t_start = args.warm_start_t
    if args.init_method == 'line':
        if t_start is None:
            t_start = 180
        x_init = build_straight_line_init(
            normalizer=dataset.normalizer,
            raw_cond=raw_cond,
            horizon=diffusion.horizon,
            batch_size=args.batch_size,
            device=diffusion.betas.device,
        )

    if custom_ts is not None:
        timesteps_seq = custom_ts
        schedule_label = 'ays_custom'
    else:
        timesteps_seq = build_timestep_schedule(
            alphas_cumprod=diffusion.alphas_cumprod,
            schedule=args.schedule,
            n_steps=args.n_steps,
            diffusion_stride=args.diffusion_stride,
            skip_t255=args.skip_t255,
            karras_rho=args.karras_rho,
            t_start=t_start,
        )
        schedule_label = args.schedule

    if args.solver == 'ddpm':
        effective_eta = 1.0
    elif args.solver in ('dpmpp_2m', 'unipc', 'heun'):
        effective_eta = 0.0
    elif args.solver == 'dpmpp_2m_sde':
        effective_eta = 0.35 if args.eta is None else args.eta
    else:  # ddim
        effective_eta = 0.0 if args.eta is None else args.eta

    # Pre-determine highlight step index (so we can stop sampling early when --save_all_steps is False)
    highlight_dir = None
    highlight_wp_dir = None
    highlight_target_idx = None
    if args.highlight_step is not None and args.highlight_step >= 0:
        highlight_dir = os.path.join(args.save_dir, f'step_{args.highlight_step}')
        highlight_wp_dir = os.path.join(args.save_dir, f'step_{args.highlight_step}_waypoints')
        target_t = (diffusion.n_timesteps - 1) - args.highlight_step
        highlight_target_idx = min(
            range(len(timesteps_seq)),
            key=lambda i: abs(timesteps_seq[i] - target_t),
        )

    n_strided = len(timesteps_seq)
    run_timesteps_seq = timesteps_seq
    if not args.save_all_steps and highlight_target_idx is not None:
        # Only need to sample up to highlight_target_idx (exact same estimator, ~2x faster!)
        run_timesteps_seq = timesteps_seq[: highlight_target_idx + 1]

    print(
        f'[ eval_estimator_strided ] init={args.init_method} (t_start={timesteps_seq[0]}, noise_scale={args.warm_start_noise_scale}) | '
        f'solver={args.solver} | schedule={schedule_label} | '
        f'n_steps={len(run_timesteps_seq)}/{n_strided} | eta={effective_eta} | repaint_steps={args.repaint_steps} | '
        f'skip_t255={args.skip_t255} | batch_size={args.batch_size} | seed={args.seed}\n'
        f'  running timesteps: {run_timesteps_seq}'
    )

    # Fix seed right before sampling so initial noise matches eval_estimator.py
    if args.seed is not None:
        utils.set_seed(args.seed)

    _, estimators, total_nfe = strided_sample_with_clean_estimators(
        diffusion=diffusion,
        cond=cond,
        batch_size=args.batch_size,
        timesteps_seq=run_timesteps_seq,
        solver=args.solver,
        eta=args.eta,
        repaint_steps=max(0, int(args.repaint_steps)),
        repaint_min_t=int(args.repaint_min_t),
        repaint_max_t=int(args.repaint_max_t),
        x_init=x_init,
        warm_start_noise_scale=args.warm_start_noise_scale,
    )

    print(f'[ eval_estimator_strided ] Sampling finished | Total U-Net NFE = {total_nfe} (vs 256 full DDPM)')

    action_dim = dataset.normalizer.action_dim
    os.makedirs(args.save_dir, exist_ok=True)

    if highlight_dir is not None and highlight_target_idx is not None:
        os.makedirs(highlight_wp_dir, exist_ok=True)
        if not args.highlight_npy_only:
            os.makedirs(highlight_dir, exist_ok=True)
        hl_strided_idx, hl_elapsed, hl_t, hl_x_recon_np = estimators[highlight_target_idx]
        print(
            f'[ eval_estimator_strided ] Saving highlight step_{hl_elapsed:03d}_t{hl_t:03d} ->\n'
            f'  waypoints: {highlight_wp_dir}\n'
            f'  images   : {highlight_dir if not args.highlight_npy_only else "(skipped via --highlight_npy_only)"}'
        )

    if not args.save_all_steps:
        if highlight_dir is None or highlight_target_idx is None:
            raise ValueError('Must set --highlight_step >= 0 unless --save_all_steps is enabled')
        hl_strided_idx, hl_elapsed, hl_t, hl_x_recon_np = estimators[highlight_target_idx]
        for idx_pos, sample_idx in enumerate(selected_indices):
            norm_obs = hl_x_recon_np[sample_idx, :, action_dim:]
            obs = dataset.normalizer.unnormalize(norm_obs, 'observations')
            np.save(os.path.join(highlight_wp_dir, f'{sample_idx}_waypoints.npy'), obs)

            if not args.highlight_npy_only:
                img = renderer.renders(
                    obs.copy(),
                    title=f'Sample {sample_idx} ({args.solver}/{schedule_label}) | t={hl_t} ({hl_strided_idx + 1}/{n_strided})',
                )
                hl_path = os.path.join(
                    highlight_dir,
                    f'estimator_eval_{sample_idx}_step_{hl_elapsed:03d}_t{hl_t:03d}.png',
                )
                imageio.imsave(hl_path, img)

            if (idx_pos + 1) % 50 == 0 or idx_pos == len(selected_indices) - 1:
                print(f'  -> Processed {idx_pos + 1}/{len(selected_indices)} samples')

        print('[ eval_estimator_strided ] Done!')
        return

    print(
        f'[ eval_estimator_strided ] Rendering {len(estimators)} estimator images '
        f'for {len(selected_indices)} sample(s) into {args.save_dir}...'
    )

    for sample_idx in selected_indices:
        sample_dir = os.path.join(args.save_dir, f'estimator_eval_{sample_idx}')
        os.makedirs(sample_dir, exist_ok=True)

        unnorm_obs_list = []
        for est_idx, (strided_idx, elapsed_step, t_val, x_recon_np) in enumerate(estimators):
            norm_obs = x_recon_np[sample_idx, :, action_dim:]  # [H, obs_dim]
            obs = dataset.normalizer.unnormalize(norm_obs, 'observations')

            if args.save_npy:
                unnorm_obs_list.append(obs)

            img = renderer.renders(
                obs.copy(),
                title=f'Sample {sample_idx} ({args.solver}/{schedule_label}) | t={t_val} ({strided_idx + 1}/{n_strided})',
            )
            out_path = os.path.join(sample_dir, f'step_{elapsed_step:03d}_t{t_val:03d}.png')
            imageio.imsave(out_path, img)

            if highlight_dir is not None and est_idx == highlight_target_idx:
                hl_path = os.path.join(
                    highlight_dir,
                    f'estimator_eval_{sample_idx}_step_{elapsed_step:03d}_t{t_val:03d}.png',
                )
                imageio.imsave(hl_path, img)
                np.save(os.path.join(highlight_wp_dir, f'{sample_idx}_waypoints.npy'), obs)

        if args.save_npy:
            np.save(os.path.join(sample_dir, 'x0_estimators.npy'), np.stack(unnorm_obs_list, axis=0))

        if (sample_idx + 1) % 10 == 0 or sample_idx == selected_indices[-1]:
            print(f'  -> Saved {len(estimators)} images to {sample_dir}')

    print('[ eval_estimator_strided ] Done!')


if __name__ == '__main__':
    main()
