"""Unguided optimal-prior diffusion sampling for RAPID."""

from __future__ import annotations

import torch


@torch.no_grad()
def sample_opd(
    self,
    num_samples,
    data,
    scene_enc,
    mean=None,
    std=None,
    mm=None,
    mmscore=None,
    if_output_diffusion_process=False,
    start_data=None,
    reverse_steps=None,
    eval_mask=None,
    sampling="ddpm",
    stride=20,
    grad_guid=None,
    cond_gen=None,
    guid_param=None,
    uc=None,
):
    """Run DDPM or DDIM with the same route priors used at training time."""
    if grad_guid is not None:
        raise ValueError("RAPID's route-prototype sampler supports unguided diffusion")
    if sampling not in ("ddpm", "ddim"):
        raise ValueError(f"unsupported sampler: {sampling!r}")
    if mean is None or std is None:
        raise ValueError("OPD sampling requires a mean and standard deviation")
    if mean.ndim == 2:
        mean = mean[:, None]
    if std.ndim == 2:
        std = std[:, None]
    if (mean.ndim != 3 or std.ndim != 3 or mean.shape[::2] != std.shape[::2]
            or mean.shape[1] not in (1, num_samples) or std.shape[1] not in (1, num_samples)):
        raise ValueError("prior tensors must have shape [agents, 1 or num_samples, latent_dim]")
    if num_samples < 1:
        raise ValueError("num_samples must be positive")
    schedule = self.var_sched
    steps = schedule.num_steps if reverse_steps is None else reverse_steps
    if not 1 <= steps <= schedule.num_steps or stride < 1 or steps % stride != 0:
        raise ValueError("reverse_steps must be within the schedule and divisible by stride")

    agents, _, latent_dim = mean.shape
    initial_noise = torch.randn(agents, num_samples, latent_dim, device=mean.device) * std
    alpha_start = schedule.alpha_bars[steps].to(mean.device)
    if start_data is None:
        current = mean * alpha_start.sqrt() + initial_noise
    else:
        start = start_data[:, None] if start_data.ndim == 2 else start_data
        current = alpha_start.sqrt() * start + (1 - alpha_start).sqrt() * initial_noise

    trace = [current] if if_output_diffusion_process else None
    for step in range(steps, 0, -stride):
        noise = torch.randn_like(initial_noise) * std if step > 1 else torch.zeros_like(initial_noise)
        beta = schedule.betas[step]
        alpha = schedule.alphas[step]
        cumulative_alpha = schedule.alpha_bars[step]
        next_cumulative_alpha = schedule.alpha_bars[step - stride]
        if cond_gen is not None:
            agent, target_latent = cond_gen
            current[agent] = target_latent.unsqueeze(0).repeat(num_samples, 1)
        beta_embedding = beta.to(current.device).repeat(agents * num_samples).unsqueeze(-1)
        denoised_noise = self.net(
            current.clone(), beta_embedding, data, scene_enc,
            num_samples=num_samples, mm=mm, mmscore=mmscore, eval_mask=eval_mask,
        )
        if sampling == "ddpm":
            step_scale = (1 - alpha) / (1 - cumulative_alpha).sqrt()
            current = (1 / alpha.sqrt()) * (current - step_scale * denoised_noise)
            current = current + schedule.get_sigmas(step, 0) * noise
        else:
            clean = (current - denoised_noise * (1 - cumulative_alpha).sqrt()) / cumulative_alpha.sqrt()
            current = next_cumulative_alpha.sqrt() * clean + (1 - next_cumulative_alpha).sqrt() * denoised_noise
        if trace is not None:
            trace.append(current)
    return current if trace is None else trace
