# Copyright (c) 2023, Zikang Zhou. All rights reserved.
"""
Multi-route prototype prior variant of DiffNetFrenet.

Builds lon×lat Frenet route prototypes per agent:
  lateral (default 9): ±2.0, ±1.5, ±1.0, ±0.5, 0 m (left-positive)
  longitudinal:
    - cruise (a=0)
    - constant accel with magnitudes uniformly sampled from an adaptive range
    - constant decel with magnitudes uniformly sampled from an adaptive range

Adaptive accel/decel range (per agent):
  a_accel_max = clip((v_max - v0) / T, 0, accel_cap)
  a_decel_max = clip((v0 - v_min) / T, 0, accel_cap)
  then uniformly sample ``route_prior_num_accel_samples`` fractions in (0, 1].

Default with num_accel_samples=3 → (3+1+3)×9 = 63 prototypes.

Edge handling:
  - along-route speed clamped to [route_prior_min_speed, v_max]
  - terminal speed therefore never below min_speed (default 0.5 m/s)
  - prototypes whose unclamped final s exceeds remaining route length are filtered out
  - delta_s forced non-negative (no reverse)
  - v0_s from history velocity rotated into the agent frame
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch

DEFAULT_LON_MODES: Tuple[str, ...] = ('accel', 'cruise', 'decel')


def parse_float_list(text: str, name: str) -> List[float]:
    values = [float(item.strip()) for item in str(text).split(',') if item.strip()]
    if not values:
        raise ValueError(f'{name} must be non-empty, got {text!r}')
    return values


def default_lateral_offsets(amplitude: float, step: float) -> List[float]:
    """Uniform lateral grid: +A, +A-step, ..., 0, ..., -A."""
    amp = float(amplitude)
    step = float(step)
    if amp <= 0:
        raise ValueError(f'lateral amplitude must be > 0, got {amp}')
    if step <= 0:
        raise ValueError(f'lateral step must be > 0, got {step}')
    n = int(round(amp / step))
    if abs(n * step - amp) > 1e-6:
        raise ValueError(f'amplitude {amp} must be an integer multiple of step {step}')
    return [amp - i * step for i in range(2 * n + 1)]


def adaptive_accel_limits(
    v0: torch.Tensor,
    v_min: torch.Tensor,
    v_max: torch.Tensor,
    horizon_s: float,
    accel_cap: float,
    accel_floor: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-agent feasible |a| for accel / decel over the prediction horizon."""
    t = max(float(horizon_s), 1e-3)
    a_accel = ((v_max - v0) / t).clamp_min(0.0)
    a_decel = ((v0 - v_min) / t).clamp_min(0.0)
    cap = float(accel_cap)
    floor = float(accel_floor)
    a_accel = a_accel.clamp(min=floor, max=cap)
    a_decel = a_decel.clamp(min=floor, max=cap)
    # If no room to accel/decel, keep 0 (collapses toward cruise after speed clamp).
    a_accel = torch.where((v_max - v0) > 1e-4, a_accel, torch.zeros_like(a_accel))
    a_decel = torch.where((v0 - v_min) > 1e-4, a_decel, torch.zeros_like(a_decel))
    return a_accel, a_decel


def uniform_accel_fractions(num_samples: int) -> List[float]:
    """Uniform fractions in (0, 1]: 1/N, 2/N, ..., 1."""
    n = int(num_samples)
    if n < 1:
        raise ValueError(f'num_accel_samples must be >= 1, got {n}')
    return [(i + 1) / float(n) for i in range(n)]


def build_longitudinal_speed_profile(
    v0: torch.Tensor,
    v_min: torch.Tensor,
    v_max: torch.Tensor,
    num_steps: int,
    dt: float,
    lon_mode: str,
    accel_mag: Union[float, torch.Tensor],
) -> torch.Tensor:
    """Constant-accel / cruise / constant-decel speed over the horizon.

    Args:
        accel_mag: scalar or [B] absolute acceleration magnitude (m/s^2).

    Returns:
        v: [B, T] per-step speed, clamped to [v_min, v_max].
    """
    mode = str(lon_mode).lower()
    if mode not in ('accel', 'cruise', 'decel'):
        raise ValueError(f'unsupported lon_mode={lon_mode!r}')

    device = v0.device
    dtype = v0.dtype
    batch_size = int(v0.shape[0])
    t = torch.arange(num_steps, device=device, dtype=dtype) * float(dt)

    if not torch.is_tensor(accel_mag):
        accel_mag = torch.full((batch_size,), float(accel_mag), device=device, dtype=dtype)
    else:
        accel_mag = accel_mag.to(device=device, dtype=dtype)
        if accel_mag.ndim == 0:
            accel_mag = accel_mag.expand(batch_size)
        if accel_mag.shape[0] != batch_size:
            raise ValueError(
                f'accel_mag batch {tuple(accel_mag.shape)} != v0 batch {batch_size}'
            )

    if mode == 'accel':
        a = accel_mag
    elif mode == 'decel':
        a = -accel_mag
    else:
        a = torch.zeros_like(accel_mag)

    v = v0.unsqueeze(1) + a.unsqueeze(1) * t.unsqueeze(0)
    if not torch.is_tensor(v_min):
        v_min = torch.full((batch_size,), float(v_min), device=device, dtype=dtype)
    if not torch.is_tensor(v_max):
        v_max = torch.full((batch_size,), float(v_max), device=device, dtype=dtype)
    v = torch.maximum(v, v_min.unsqueeze(1))
    v = torch.minimum(v, v_max.unsqueeze(1))
    return v


def build_lateral_offset_profile(
    d0: torch.Tensor,
    target_d: float,
    num_steps: int,
    use_current_lateral: bool,
) -> torch.Tensor:
    """Linear blend from current lateral (or 0) to target offset (left-positive)."""
    device = d0.device
    dtype = d0.dtype
    progress = torch.linspace(0.0, 1.0, num_steps, device=device, dtype=dtype)
    start = d0 if use_current_lateral else torch.zeros_like(d0)
    target = torch.full_like(d0, float(target_d))
    return (
        start.unsqueeze(1) * (1.0 - progress.unsqueeze(0))
        + target.unsqueeze(1) * progress.unsqueeze(0)
    )


class RoutePrototypePriorMixin:
    """DiffNetFrenet with adaptive lon×lat route-prototype priors."""

    def __init__(self, args, **kwargs) -> None:
        super().__init__(args, **kwargs)
        self._init_multi_route_prototype_args(args)

    def add_extra_param(self, args) -> None:
        super().add_extra_param(args)
        self._init_multi_route_prototype_args(args)

    def _init_multi_route_prototype_args(self, args) -> None:
        self.route_prior_multi_prototype = bool(
            getattr(args, 'route_prior_multi_prototype', getattr(self, 'route_prior_multi_prototype', True))
        )
        # Comfort / hard cap for adaptive |a|; actual |a| is min(feasible, cap).
        self.route_prior_accel = float(
            getattr(args, 'route_prior_accel', getattr(self, 'route_prior_accel', 2.5))
        )
        self.route_prior_accel_floor = float(
            getattr(args, 'route_prior_accel_floor', getattr(self, 'route_prior_accel_floor', 0.0))
        )
        self.route_prior_num_accel_samples = int(
            getattr(
                args,
                'route_prior_num_accel_samples',
                getattr(self, 'route_prior_num_accel_samples', 3),
            )
        )
        if self.route_prior_num_accel_samples < 1:
            raise ValueError('route_prior_num_accel_samples must be >= 1')
        self.route_prior_route_len_tol = float(
            getattr(
                args,
                'route_prior_route_len_tol',
                getattr(self, 'route_prior_route_len_tol', 1e-3),
            )
        )

        self.route_prior_lat_amplitude = float(
            getattr(args, 'route_prior_lat_amplitude', getattr(self, 'route_prior_lat_amplitude', 2.0))
        )
        self.route_prior_lat_step = float(
            getattr(args, 'route_prior_lat_step', getattr(self, 'route_prior_lat_step', 0.5))
        )
        lat_offsets_text = getattr(args, 'route_prior_lat_offsets', None)
        if lat_offsets_text is None:
            self.route_prior_lat_offsets = default_lateral_offsets(
                self.route_prior_lat_amplitude, self.route_prior_lat_step,
            )
        else:
            self.route_prior_lat_offsets = parse_float_list(
                lat_offsets_text, 'route_prior_lat_offsets',
            )

        lon_modes_text = getattr(args, 'route_prior_lon_modes', None)
        if lon_modes_text is None:
            self.route_prior_lon_modes = list(DEFAULT_LON_MODES)
        else:
            modes = [item.strip().lower() for item in str(lon_modes_text).split(',') if item.strip()]
            if not modes:
                raise ValueError(f'route_prior_lon_modes must be non-empty, got {lon_modes_text!r}')
            for mode in modes:
                if mode not in ('accel', 'cruise', 'decel'):
                    raise ValueError(f'unsupported lon mode {mode!r}; expected accel|cruise|decel')
            self.route_prior_lon_modes = modes
        self._last_prototype_labels: List[str] = []

    def get_route_prototype_specs(self) -> List[Dict[str, object]]:
        """Ordered specs: lon(mode, accel_frac) × lat_offset."""
        specs: List[Dict[str, object]] = []
        fracs = uniform_accel_fractions(self.route_prior_num_accel_samples)
        lon_entries: List[Tuple[str, float]] = []
        for lon_mode in self.route_prior_lon_modes:
            if lon_mode == 'cruise':
                lon_entries.append(('cruise', 0.0))
            else:
                for frac in fracs:
                    lon_entries.append((lon_mode, float(frac)))

        for lon_mode, accel_frac in lon_entries:
            for lat_offset in self.route_prior_lat_offsets:
                if lat_offset > 1e-8:
                    lat_tag = f'L{abs(lat_offset):g}'
                elif lat_offset < -1e-8:
                    lat_tag = f'R{abs(lat_offset):g}'
                else:
                    lat_tag = 'C0'
                if lon_mode == 'cruise':
                    lon_tag = 'cruise'
                else:
                    lon_tag = f'{lon_mode}_a{accel_frac:.2f}'
                specs.append(
                    {
                        'lon_mode': lon_mode,
                        'accel_frac': float(accel_frac),
                        'lat_offset': float(lat_offset),
                        'label': f'{lon_tag}_{lat_tag}',
                    }
                )
        return specs

    def _compute_route_prior_geometry(
        self,
        data,
        focal_indices: torch.Tensor,
        eval_mask_focal: torch.Tensor,
        num_future_steps: int,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        geometry, route_valid = super()._compute_route_prior_geometry(
            data, focal_indices, eval_mask_focal, num_future_steps,
        )
        geometry['d0'] = geometry['d_profile'][:, 0].clone()

        eps = 1e-6
        agent = data['agent']
        eval_agent_idx = focal_indices[eval_mask_focal]
        hist_step = int(self.num_historical_steps)
        dt = float(self.route_prior_dt)
        device = geometry['device']
        dtype = geometry['dtype']

        heading = agent['heading'][eval_agent_idx, hist_step - 1].to(device=device, dtype=dtype)
        if 'velocity' in agent and agent['velocity'] is not None:
            v_world = agent['velocity'][eval_agent_idx, hist_step - 1, :2].to(device=device, dtype=dtype)
        else:
            pos_hist = agent['position'][eval_agent_idx, :hist_step, :2].to(device=device, dtype=dtype)
            v_world = (pos_hist[:, -1] - pos_hist[:, -2]) / max(dt, eps)

        cos_h = torch.cos(heading)
        sin_h = torch.sin(heading)
        v_x = v_world[:, 0] * cos_h + v_world[:, 1] * sin_h
        v_y = -v_world[:, 0] * sin_h + v_world[:, 1] * cos_h
        v_xy_local = torch.stack([v_x, v_y], dim=-1)

        route_points = geometry['route_points']
        a = route_points[:, 0, :]
        b = route_points[:, 1, :]
        seg0 = b - a
        seg0_len = seg0.norm(dim=-1).clamp_min(eps)
        route_tangent0 = seg0 / seg0_len.unsqueeze(-1)
        v0_s = (v_xy_local * route_tangent0).sum(dim=-1).clamp_min(0.0)

        geometry['v0_s'] = v0_s
        geometry['v_xy_local'] = v_xy_local
        geometry['v_world'] = v_world
        geometry['heading'] = heading
        geometry['route_tangent0'] = route_tangent0
        return geometry, route_valid

    def _adaptive_accel_mags(
        self,
        geometry: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = int(geometry['batch_size'])
        num_steps = int(geometry['num_steps'])
        device = geometry['device']
        dtype = geometry['dtype']
        dt = float(self.route_prior_dt)
        v_min = float(self.route_prior_min_speed)
        horizon_s = max((num_steps - 1) * dt, dt)

        v0 = geometry['v0_s'].clamp(min=v_min)
        v0 = torch.minimum(v0, geometry['v_max'])
        v_min_t = torch.full((batch_size,), v_min, device=device, dtype=dtype)
        return adaptive_accel_limits(
            v0=v0,
            v_min=v_min_t,
            v_max=geometry['v_max'],
            horizon_s=horizon_s,
            accel_cap=float(self.route_prior_accel),
            accel_floor=float(self.route_prior_accel_floor),
        )

    def _build_route_prototype_profile(
        self,
        geometry: Dict[str, torch.Tensor],
        lon_mode: str,
        lat_offset: float,
        accel_frac: float = 1.0,
        a_accel_max: Optional[torch.Tensor] = None,
        a_decel_max: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        batch_size = int(geometry['batch_size'])
        num_steps = int(geometry['num_steps'])
        device = geometry['device']
        dtype = geometry['dtype']
        dt = float(self.route_prior_dt)
        v_min = float(self.route_prior_min_speed)

        v0 = geometry['v0_s'].clamp(min=v_min)
        v0 = torch.minimum(v0, geometry['v_max'])
        v_min_t = torch.full((batch_size,), v_min, device=device, dtype=dtype)

        if a_accel_max is None or a_decel_max is None:
            a_accel_max, a_decel_max = self._adaptive_accel_mags(geometry)

        mode = str(lon_mode).lower()
        frac = float(accel_frac)
        if mode == 'accel':
            accel_mag = a_accel_max * frac
        elif mode == 'decel':
            accel_mag = a_decel_max * frac
        else:
            accel_mag = torch.zeros(batch_size, device=device, dtype=dtype)

        v_profile = build_longitudinal_speed_profile(
            v0=v0,
            v_min=v_min_t,
            v_max=geometry['v_max'],
            num_steps=num_steps,
            dt=dt,
            lon_mode=mode,
            accel_mag=accel_mag,
        )

        delta_s = v_profile * dt
        s_rel = torch.cumsum(delta_s, dim=1)
        final_s_raw = s_rel[:, -1]
        route_remaining = geometry['route_remaining']
        # Exceeding remaining route length → filtered out later (not softly clamped in).
        tol = float(getattr(self, 'route_prior_route_len_tol', 1e-3))
        within_route = final_s_raw <= (route_remaining + tol)

        # Encode only on-route coordinates (clamp is a no-op for within_route samples).
        s_rel_clamped = torch.minimum(s_rel, route_remaining.unsqueeze(1))
        delta_s_out = torch.zeros(batch_size, num_steps, device=device, dtype=dtype)
        delta_s_out[:, 0] = s_rel_clamped[:, 0]
        if num_steps > 1:
            delta_s_out[:, 1:] = s_rel_clamped[:, 1:] - s_rel_clamped[:, :-1]
        delta_s_out = delta_s_out.clamp_min(0.0)

        d0 = geometry.get('d0', geometry['d_profile'][:, 0])
        d_profile = build_lateral_offset_profile(
            d0=d0,
            target_d=float(lat_offset),
            num_steps=num_steps,
            use_current_lateral=bool(self.route_prior_use_current_lateral),
        )

        x_route_prior = torch.stack([delta_s_out, d_profile], dim=-1).reshape(
            batch_size, 2 * num_steps,
        )
        within_route = within_route & geometry['route_valid']

        debug_tensors = {
            'delta_s': delta_s_out,
            'd': d_profile,
            'v_prior': v_profile[:, 0],
            'v_profile': v_profile,
            'v_final': v_profile[:, -1],
            'final_s': final_s_raw,
            'final_s_clamped': s_rel_clamped[:, -1],
            'route_remaining': route_remaining,
            'within_route': within_route,
            'lon_mode': lon_mode,
            'accel_frac': float(accel_frac),
            'accel_mag': accel_mag.detach(),
            'lat_offset': float(lat_offset),
            'speed_scale': torch.tensor(1.0, device=device),
        }
        return x_route_prior, debug_tensors

    def _compute_route_prototype_profile(
        self,
        geometry: Dict[str, torch.Tensor],
        lon_mode: str,
        lat_offset: float,
        accel_frac: float = 1.0,
        a_accel_max: Optional[torch.Tensor] = None,
        a_decel_max: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        x_route_prior, debug_tensors = self._build_route_prototype_profile(
            geometry, lon_mode, lat_offset, accel_frac, a_accel_max, a_decel_max,
        )
        z_raw = self._encode_x_frenet_to_latent(x_route_prior)
        z_norm = self.normalize(z_raw, self.latent_mean, self.latent_std)
        route_valid = geometry['route_valid']
        if not bool(route_valid.all()):
            z_norm = torch.where(route_valid.unsqueeze(-1), z_norm, torch.zeros_like(z_norm))
        return z_norm, x_route_prior, debug_tensors

    def _filter_prototypes_within_route(
        self,
        profile_means: torch.Tensor,
        profile_debugs: List[Dict[str, torch.Tensor]],
        labels: List[str],
    ) -> Tuple[torch.Tensor, List[Dict[str, torch.Tensor]], List[str], torch.Tensor]:
        """Drop prototypes whose final s exceeds remaining route length.

        ``profile_means`` is [B, K, D]. Validity can differ per agent, so we keep
        per-agent valid subsets and pad to a common K by cycling valid entries.
        If an agent has no valid prototype, fall back to the candidate with the
        smallest final_s (least overflow).
        """
        if profile_means.dim() != 3:
            raise ValueError(f'profile_means must be [B, K, D], got {tuple(profile_means.shape)}')
        batch_size, num_all, dim = profile_means.shape
        device = profile_means.device
        dtype = profile_means.dtype

        within = torch.stack([dbg['within_route'] for dbg in profile_debugs], dim=1)  # [B, K]
        final_s = torch.stack([dbg['final_s'] for dbg in profile_debugs], dim=1)  # [B, K]

        valid_counts = within.sum(dim=1)
        # Fallback index per agent: least along-route progress.
        fallback_idx = final_s.argmin(dim=1)

        selected_idx: List[torch.Tensor] = []
        max_keep = 1
        for b in range(batch_size):
            idxs = torch.nonzero(within[b], as_tuple=False).squeeze(-1)
            if idxs.numel() == 0:
                idxs = fallback_idx[b:b + 1]
            selected_idx.append(idxs)
            max_keep = max(max_keep, int(idxs.numel()))

        out_means = torch.zeros(batch_size, max_keep, dim, device=device, dtype=dtype)
        keep_mask = torch.zeros(batch_size, max_keep, device=device, dtype=torch.bool)
        # Debug / labels: use batch-0 ordering when possible; else generic ids.
        ref_idxs = selected_idx[0]
        out_debugs: List[Dict[str, torch.Tensor]] = []
        out_labels: List[str] = []
        for j in range(max_keep):
            src = int(ref_idxs[j % int(ref_idxs.numel())].item())
            out_debugs.append(profile_debugs[src])
            out_labels.append(labels[src] if j < int(ref_idxs.numel()) else f'{labels[src]}#pad')

        for b in range(batch_size):
            idxs = selected_idx[b]
            n = int(idxs.numel())
            for j in range(max_keep):
                src = int(idxs[j % n].item())
                out_means[b, j] = profile_means[b, src]
                keep_mask[b, j] = True if j < n else False

        self._last_prototype_filter_stats = {
            'num_candidates': num_all,
            'num_kept': max_keep,
            'valid_counts': valid_counts.detach(),
            'num_fallback_agents': int((valid_counts == 0).sum().item()),
        }
        return out_means, out_debugs, out_labels, keep_mask

    def _compute_multi_route_prototype_frenet_latent(
        self,
        data,
        focal_indices: torch.Tensor,
        eval_mask_focal: torch.Tensor,
        num_future_steps: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[Dict[str, torch.Tensor]], torch.Tensor]:
        """Build adaptive lon×lat prototype priors, filtering over-length ones."""
        geometry, _route_valid = self._compute_route_prior_geometry(
            data, focal_indices, eval_mask_focal, num_future_steps,
        )
        a_accel_max, a_decel_max = self._adaptive_accel_mags(geometry)
        specs = self.get_route_prototype_specs()
        profile_means: List[torch.Tensor] = []
        profile_debugs: List[Dict[str, torch.Tensor]] = []
        labels: List[str] = []
        for spec in specs:
            z_norm, _x_route_prior, profile_debug = self._compute_route_prototype_profile(
                geometry,
                lon_mode=str(spec['lon_mode']),
                lat_offset=float(spec['lat_offset']),
                accel_frac=float(spec['accel_frac']),
                a_accel_max=a_accel_max,
                a_decel_max=a_decel_max,
            )
            profile_means.append(z_norm)
            profile_debugs.append(profile_debug)
            labels.append(str(spec['label']))

        stacked = torch.stack(profile_means, dim=1)
        filtered_means, filtered_debugs, filtered_labels, _keep_mask = (
            self._filter_prototypes_within_route(stacked, profile_debugs, labels)
        )

        self._last_prototype_labels = filtered_labels
        profile_std = float(self.route_prior_profile_std)
        route_profile_stds = torch.ones_like(filtered_means) * profile_std
        profile_ids = torch.arange(
            filtered_means.size(1),
            device=filtered_means.device,
            dtype=filtered_means.dtype,
        )
        return filtered_means, route_profile_stds, filtered_debugs, profile_ids

    def _compute_multi_speed_route_prior_frenet_latent(
        self,
        data,
        focal_indices: torch.Tensor,
        eval_mask_focal: torch.Tensor,
        num_future_steps: int,
    ):
        if bool(getattr(self, 'route_prior_multi_prototype', False)):
            return self._compute_multi_route_prototype_frenet_latent(
                data, focal_indices, eval_mask_focal, num_future_steps,
            )
        return super()._compute_multi_speed_route_prior_frenet_latent(
            data, focal_indices, eval_mask_focal, num_future_steps,
        )

    def _maybe_debug_multi_speed_route_prior(
        self,
        *,
        route_profile_means: torch.Tensor,
        route_profile_stds: torch.Tensor,
        speed_scales: torch.Tensor,
        profile_debugs: List[Dict[str, torch.Tensor]],
    ) -> None:
        if bool(getattr(self, 'route_prior_multi_prototype', False)):
            self._maybe_debug_multi_route_prototype(
                route_profile_means=route_profile_means,
                route_profile_stds=route_profile_stds,
                profile_labels=self._last_prototype_labels or [
                    f'proto_{i}' for i in range(route_profile_means.size(1))
                ],
                profile_debugs=profile_debugs,
            )
            return
        super()._maybe_debug_multi_speed_route_prior(
            route_profile_means=route_profile_means,
            route_profile_stds=route_profile_stds,
            speed_scales=speed_scales,
            profile_debugs=profile_debugs,
        )

    def _maybe_debug_multi_route_prototype(
        self,
        *,
        route_profile_means: torch.Tensor,
        route_profile_stds: torch.Tensor,
        profile_labels: Sequence[str],
        profile_debugs: List[Dict[str, torch.Tensor]],
    ) -> None:
        if not self.debug_route_prior or self._route_prior_debug_count >= 3:
            return
        self._route_prior_debug_count += 1

        def _stat(name: str, tensor: torch.Tensor) -> None:
            t = tensor.detach().float()
            print(
                f'[debug_route_prior] {name}: '
                f'mean={t.mean().item():.4f} std={t.std().item():.4f} '
                f'min={t.min().item():.4f} max={t.max().item():.4f}'
            )

        print(f'[debug_route_prior] dump #{self._route_prior_debug_count} prior_type={self.prior_type}')
        stats = getattr(self, '_last_prototype_filter_stats', None)
        extra = ''
        if stats is not None:
            extra = (
                f" candidates={stats['num_candidates']} kept={stats['num_kept']} "
                f"fallback_agents={stats['num_fallback_agents']}"
            )
        print(
            f'[debug_route_prior] route_prior_multi_prototype=True '
            f'num_prototypes={len(profile_labels)} '
            f'accel_cap={self.route_prior_accel} '
            f'num_accel_samples={self.route_prior_num_accel_samples} '
            f'lat_offsets={self.route_prior_lat_offsets} '
            f'route_prior_profile_std={self.route_prior_profile_std}'
            f'{extra}'
        )
        for idx, label in enumerate(profile_labels):
            print(f'[debug_route_prior] prototype {idx}:{label}:')
            _stat('  z_norm', route_profile_means[:, idx, :])
            _stat('  v_final', profile_debugs[idx]['v_final'])
            _stat('  final_s', profile_debugs[idx]['final_s'])
            if 'accel_mag' in profile_debugs[idx]:
                _stat('  accel_mag', profile_debugs[idx]['accel_mag'])
            _stat('  profile_std', route_profile_stds[:, idx, :])

    @classmethod
    def add_model_specific_args(cls, parent_parser):
        parser = super().add_model_specific_args(parent_parser)
        parser.add_argument(
            '--route_prior_multi_prototype',
            action='store_true',
            default=True,
            help='Use lon×lat route prototypes instead of speed-scale multi-speed priors',
        )
        parser.add_argument(
            '--no_route_prior_multi_prototype',
            action='store_false',
            dest='route_prior_multi_prototype',
        )
        parser.add_argument(
            '--route_prior_accel',
            type=float,
            default=2.5,
            help='Adaptive |a| comfort/hard cap (m/s^2); actual a = min(feasible, cap)',
        )
        parser.add_argument(
            '--route_prior_accel_floor',
            type=float,
            default=0.0,
            help='Optional lower clamp on adaptive |a| when feasible headroom exists',
        )
        parser.add_argument(
            '--route_prior_num_accel_samples',
            type=int,
            default=3,
            help='Uniform samples of accel/decel magnitude as fractions of adaptive max',
        )
        parser.add_argument(
            '--route_prior_lat_amplitude',
            type=float,
            default=2.0,
            help='Lateral amplitude A (m); default offsets = A, A-step, ..., -A',
        )
        parser.add_argument(
            '--route_prior_lat_step',
            type=float,
            default=0.5,
            help='Lateral offset spacing (m)',
        )
        parser.add_argument(
            '--route_prior_lat_offsets',
            type=str,
            default=None,
            help='Optional comma-separated lateral offsets (m). Overrides amplitude grid.',
        )
        parser.add_argument(
            '--route_prior_lon_modes',
            type=str,
            default='accel,cruise,decel',
            help='Comma-separated longitudinal mode families',
        )
        parser.add_argument(
            '--route_prior_route_len_tol',
            type=float,
            default=1e-3,
            help='Tolerance (m) when testing final_s <= route_remaining; over-length protos are dropped',
        )
        return parser
