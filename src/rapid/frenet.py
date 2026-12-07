from typing import Optional, Tuple

import torch


def project_xy_to_route_frenet_torch(
    xy: torch.Tensor,
    route_points: torch.Tensor,
    route_s: torch.Tensor,
    route_mask: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Project XY trajectories onto a sampled route polyline.

    Args:
        xy: [B, K, T, 2] or [B, T, 2] agent-local or route-aligned XY.
        route_points: [B, P, 2] polyline vertices in the same frame as xy.
        route_s: [B, P] cumulative arc-length at each route vertex.
        route_mask: [B, P] valid route point mask.

    Returns:
        s: [B, K, T] or [B, T] arc-length coordinate on route.
        d: [B, K, T] or [B, T] signed lateral offset.
    """
    squeeze_k = False
    if xy.dim() == 3:
        xy = xy.unsqueeze(1)
        squeeze_k = True
    if xy.dim() != 4:
        raise ValueError(f"xy must be [B, T, 2] or [B, K, T, 2], got {tuple(xy.shape)}")

    batch_size, num_modes, num_steps, _ = xy.shape
    num_points = route_points.size(1)
    if num_points < 2:
        s = torch.zeros(batch_size, num_modes, num_steps, device=xy.device, dtype=xy.dtype)
        d = torch.zeros_like(s)
        return (s.squeeze(1), d.squeeze(1)) if squeeze_k else (s, d)

    a = route_points[:, :-1, :]
    b = route_points[:, 1:, :]
    seg = b - a
    seg_len2 = (seg ** 2).sum(-1).clamp_min(eps)
    seg_len = seg_len2.sqrt()

    xy_e = xy.unsqueeze(3)
    a_e = a[:, None, None, :, :]
    seg_e = seg[:, None, None, :, :]

    ap = xy_e - a_e
    t = (ap * seg_e).sum(-1) / seg_len2[:, None, None, :]
    t = t.clamp(0.0, 1.0)

    proj = a_e + t.unsqueeze(-1) * seg_e
    diff = xy_e - proj
    dist2 = (diff ** 2).sum(-1)

    if route_mask is not None:
        seg_valid = route_mask[:, :-1] & route_mask[:, 1:]
        dist2 = dist2.masked_fill(~seg_valid[:, None, None, :], float("inf"))

    best_idx = dist2.argmin(dim=-1)

    s_start = route_s[:, :-1]
    s_delta = (route_s[:, 1:] - route_s[:, :-1]).clamp_min(0.0)
    s_seg = s_start[:, None, None, :] + t * s_delta[:, None, None, :]
    s_pred = torch.gather(s_seg, dim=3, index=best_idx.unsqueeze(-1)).squeeze(-1)

    cross = seg_e[..., 0] * diff[..., 1] - seg_e[..., 1] * diff[..., 0]
    d_seg = cross / seg_len[:, None, None, :].clamp_min(eps)
    d_pred = torch.gather(d_seg, dim=3, index=best_idx.unsqueeze(-1)).squeeze(-1)

    if squeeze_k:
        return s_pred.squeeze(1), d_pred.squeeze(1)
    return s_pred, d_pred


def s_d_to_x_frenet_torch(
    s_pred: torch.Tensor,
    d_pred: torch.Tensor,
    s0: torch.Tensor,
) -> torch.Tensor:
    """Convert projected (s, d) to interleaved Frenet vector [delta_s, d, ...]."""
    squeeze_k = False
    if s_pred.dim() == 2:
        s_pred = s_pred.unsqueeze(1)
        d_pred = d_pred.unsqueeze(1)
        squeeze_k = True
    elif s_pred.dim() != 3:
        raise ValueError(f"s_pred must be [B, T] or [B, K, T], got {tuple(s_pred.shape)}")

    batch_size, num_modes, num_steps = s_pred.shape
    s0_flat = s0.reshape(batch_size)
    if s0_flat.numel() != batch_size:
        raise ValueError(
            f"s0 must have one value per batch item, got s0={tuple(s0.shape)} for batch_size={batch_size}"
        )

    delta_s = torch.zeros_like(s_pred)
    # [B, 1] broadcasts with [B, K]; reshape(-1, 1, 1) would incorrectly yield [B, B, K].
    s0_view = s0_flat.view(batch_size, 1)
    delta_s[:, :, 0] = s_pred[:, :, 0] - s0_view
    if num_steps > 1:
        delta_s[:, :, 1:] = s_pred[:, :, 1:] - s_pred[:, :, :-1]

    x_frenet = torch.stack([delta_s, d_pred], dim=-1).reshape(batch_size, num_modes, -1)
    if squeeze_k:
        return x_frenet.squeeze(1)
    return x_frenet


def x_frenet_to_s_d_torch(
    x_frenet: torch.Tensor,
    history_s0: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Parse interleaved Frenet vectors [delta_s, d, ...] to absolute (s, d)."""
    squeeze_k = False
    if x_frenet.dim() == 2:
        x_frenet = x_frenet.unsqueeze(1)
        squeeze_k = True
    if x_frenet.dim() != 3:
        raise ValueError(f"x_frenet must be [B, D] or [B, K, D], got {tuple(x_frenet.shape)}")

    batch_size, num_modes, feat_dim = x_frenet.shape
    if feat_dim % 2 != 0:
        raise ValueError(f"x_frenet last dim must be even, got {feat_dim}")
    num_steps = feat_dim // 2
    pairs = x_frenet.reshape(batch_size, num_modes, num_steps, 2)
    delta_s = pairs[..., 0]
    d = pairs[..., 1]
    s0 = history_s0.reshape(batch_size).view(batch_size, 1, 1)
    s_m = s0 + torch.cumsum(delta_s, dim=-1)
    if squeeze_k:
        return s_m.squeeze(1), d.squeeze(1)
    return s_m, d


def route_frenet_to_xy_torch(
    s_m: torch.Tensor,
    d_m: torch.Tensor,
    route_points: torch.Tensor,
    route_s: torch.Tensor,
    route_mask: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Convert route-centric Frenet (s, d) back to XY in the route polyline frame."""
    squeeze_k = False
    if s_m.dim() == 2:
        s_m = s_m.unsqueeze(1)
        d_m = d_m.unsqueeze(1)
        squeeze_k = True
    if s_m.dim() != 3:
        raise ValueError(f"s_m must be [B, T] or [B, K, T], got {tuple(s_m.shape)}")

    batch_size, num_modes, num_steps = s_m.shape
    num_points = route_points.size(1)
    if num_points < 2:
        xy = torch.zeros(batch_size, num_modes, num_steps, 2, device=s_m.device, dtype=s_m.dtype)
        return xy.squeeze(1) if squeeze_k else xy

    if route_mask is not None:
        valid_counts = route_mask.sum(dim=-1).long().clamp_min(2)
        max_s = route_s.gather(1, (valid_counts - 1).unsqueeze(-1)).squeeze(-1)
    else:
        max_s = route_s[:, -1].clamp_min(eps)
    s_clipped = s_m.clamp_min(0.0)
    s_clipped = torch.minimum(s_clipped, max_s.view(batch_size, 1, 1))

    a_pts = route_points[:, :-1, :]
    b_pts = route_points[:, 1:, :]
    s_flat = s_clipped.reshape(batch_size, -1)
    seg_idx = torch.searchsorted(route_s.contiguous(), s_flat.contiguous(), right=True) - 1
    seg_idx = seg_idx.clamp(0, num_points - 2).reshape(batch_size, num_modes, num_steps)

    batch_arange = torch.arange(batch_size, device=s_m.device).view(batch_size, 1, 1).expand_as(seg_idx)
    a = a_pts[batch_arange, seg_idx]
    b = b_pts[batch_arange, seg_idx]
    s_a = route_s[:, :-1][batch_arange, seg_idx]
    s_b = route_s[:, 1:][batch_arange, seg_idx]
    seg_len = (s_b - s_a).clamp_min(eps)
    ratio = ((s_clipped - s_a) / seg_len).clamp(0.0, 1.0)

    center = a + ratio.unsqueeze(-1) * (b - a)
    seg = b - a
    theta = torch.atan2(seg[..., 1], seg[..., 0])
    normal = torch.stack([-torch.sin(theta), torch.cos(theta)], dim=-1)
    xy = center + d_m.unsqueeze(-1) * normal
    return xy.squeeze(1) if squeeze_k else xy


def decode_x_frenet_to_xy_torch(
    x_frenet: torch.Tensor,
    history_s0: torch.Tensor,
    route_points: torch.Tensor,
    route_s: torch.Tensor,
    route_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Decode interleaved Frenet vectors to agent-local XY using an oracle route."""
    s_m, d_m = x_frenet_to_s_d_torch(x_frenet, history_s0)
    return route_frenet_to_xy_torch(s_m, d_m, route_points, route_s, route_mask)


def delta_x_frenet_to_abs_x_frenet_np(x_frenet_delta: "np.ndarray") -> "np.ndarray":
    """Convert incremental [delta_s, d, ...] to absolute [s_rel, d, ...] (s_rel = cumsum(delta_s))."""
    import numpy as np

    arr = np.asarray(x_frenet_delta, dtype=np.float64).reshape(-1)
    if arr.size % 2 != 0:
        raise ValueError(f"x_frenet length must be even, got {arr.size}")
    pairs = arr.reshape(-1, 2)
    s_rel = np.cumsum(pairs[:, 0])
    return np.stack([s_rel, pairs[:, 1]], axis=-1).reshape(-1).astype(np.float64)


def abs_x_frenet_to_s_d_torch(
    x_frenet_abs: torch.Tensor,
    history_s0: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Parse absolute Frenet vectors [s_rel, d, ...] to absolute (s, d) with s = s0 + s_rel."""
    squeeze_k = False
    if x_frenet_abs.dim() == 2:
        x_frenet_abs = x_frenet_abs.unsqueeze(1)
        squeeze_k = True
    if x_frenet_abs.dim() != 3:
        raise ValueError(f"x_frenet_abs must be [B, D] or [B, K, D], got {tuple(x_frenet_abs.shape)}")

    batch_size, num_modes, feat_dim = x_frenet_abs.shape
    if feat_dim % 2 != 0:
        raise ValueError(f"x_frenet_abs last dim must be even, got {feat_dim}")
    num_steps = feat_dim // 2
    pairs = x_frenet_abs.reshape(batch_size, num_modes, num_steps, 2)
    s_rel = pairs[..., 0]
    d = pairs[..., 1]
    s0 = history_s0.reshape(batch_size).view(batch_size, 1, 1)
    s_m = s0 + s_rel
    if squeeze_k:
        return s_m.squeeze(1), d.squeeze(1)
    return s_m, d


def s_d_to_abs_x_frenet_torch(
    s_pred: torch.Tensor,
    d_pred: torch.Tensor,
    s0: torch.Tensor,
) -> torch.Tensor:
    """Convert projected (s, d) to absolute interleaved Frenet [s_rel, d, ...] with s_rel = s - s0."""
    squeeze_k = False
    if s_pred.dim() == 2:
        s_pred = s_pred.unsqueeze(1)
        d_pred = d_pred.unsqueeze(1)
        squeeze_k = True
    elif s_pred.dim() != 3:
        raise ValueError(f"s_pred must be [B, T] or [B, K, T], got {tuple(s_pred.shape)}")

    batch_size, num_modes, _num_steps = s_pred.shape
    s0_flat = s0.reshape(batch_size)
    if s0_flat.numel() != batch_size:
        raise ValueError(
            f"s0 must have one value per batch item, got s0={tuple(s0.shape)} for batch_size={batch_size}"
        )
    s_rel = s_pred - s0_flat.view(batch_size, 1, 1)
    x_frenet = torch.stack([s_rel, d_pred], dim=-1).reshape(batch_size, num_modes, -1)
    if squeeze_k:
        return x_frenet.squeeze(1)
    return x_frenet


def decode_abs_x_frenet_to_xy_torch(
    x_frenet_abs: torch.Tensor,
    history_s0: torch.Tensor,
    route_points: torch.Tensor,
    route_s: torch.Tensor,
    route_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Decode absolute Frenet vectors [s_rel, d, ...] to agent-local XY via oracle route."""
    s_m, d_m = abs_x_frenet_to_s_d_torch(x_frenet_abs, history_s0)
    return route_frenet_to_xy_torch(s_m, d_m, route_points, route_s, route_mask)
