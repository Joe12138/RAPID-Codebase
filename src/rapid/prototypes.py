"""Build Frenet route prototypes without loading a diffusion checkpoint."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import torch

from ._prototype_prior import DEFAULT_LON_MODES, RoutePrototypePriorMixin


@dataclass(frozen=True)
class PrototypeConfig:
    """Kinematic limits and sampling grid, in meters and seconds."""

    steps: int = 60
    dt: float = 0.1
    min_speed: float = 0.5
    accel_cap: float = 2.5
    accel_floor: float = 0.0
    accel_samples: int = 3
    lateral_amplitude: float = 2.0
    lateral_step: float = 0.5
    lateral_offsets: tuple[float, ...] | None = None
    longitudinal_modes: tuple[str, ...] = DEFAULT_LON_MODES
    use_current_lateral: bool = True
    route_length_tolerance: float = 1e-3


@dataclass(frozen=True)
class FrenetPrototypes:
    """Candidate vectors [B, K, T, 2] and their route-length validity [B, K]."""

    values: torch.Tensor
    valid: torch.Tensor
    labels: tuple[str, ...]


class FrenetPrototypePrior(RoutePrototypePriorMixin):
    """Generate adaptive longitudinal × lateral candidates, independent of a model."""

    def __init__(self, config: PrototypeConfig = PrototypeConfig()) -> None:
        if config.steps < 1 or config.dt <= 0 or config.min_speed < 0:
            raise ValueError("steps and dt must be positive and min_speed nonnegative")
        if not 0 <= config.accel_floor <= config.accel_cap:
            raise ValueError("accelerations must satisfy 0 <= accel_floor <= accel_cap")
        if config.route_length_tolerance < 0:
            raise ValueError("route_length_tolerance must be nonnegative")
        self.config = config
        self.route_prior_dt = config.dt
        self.route_prior_min_speed = config.min_speed
        self.route_prior_use_current_lateral = config.use_current_lateral
        self._init_multi_route_prototype_args(SimpleNamespace(
            route_prior_accel=config.accel_cap,
            route_prior_accel_floor=config.accel_floor,
            route_prior_num_accel_samples=config.accel_samples,
            route_prior_lat_amplitude=config.lateral_amplitude,
            route_prior_lat_step=config.lateral_step,
            route_prior_lat_offsets=(
                ",".join(map(str, config.lateral_offsets)) if config.lateral_offsets is not None else None
            ),
            route_prior_lon_modes=",".join(config.longitudinal_modes),
            route_prior_route_len_tol=config.route_length_tolerance,
        ))

    def __call__(
        self,
        speed: torch.Tensor,
        lateral_offset: torch.Tensor,
        max_speed: torch.Tensor,
        remaining_distance: torch.Tensor,
    ) -> FrenetPrototypes:
        """Use along-route speed, left-positive offset, speed cap and available arc length."""
        if speed.ndim != 1 or speed.numel() == 0 or not speed.is_floating_point():
            raise ValueError("speed must be a nonempty floating-point [B] tensor")
        inputs = [speed, lateral_offset.to(speed), max_speed.to(speed), remaining_distance.to(speed)]
        if any(value.shape != speed.shape or not bool(torch.isfinite(value).all()) for value in inputs):
            raise ValueError("prototype inputs must be finite tensors of the same shape [B]")
        speed, lateral_offset, max_speed, remaining_distance = inputs
        if bool((remaining_distance < 0).any()) or bool((max_speed < self.config.min_speed).any()):
            raise ValueError("remaining distance must be nonnegative and max speed at least min_speed")
        geometry = {
            "batch_size": speed.numel(),
            "num_steps": self.config.steps,
            "device": speed.device,
            "dtype": speed.dtype,
            "v0_s": speed,
            "v_max": max_speed,
            "d0": lateral_offset,
            "d_profile": lateral_offset.unsqueeze(1),
            "route_remaining": remaining_distance,
            "route_valid": torch.ones_like(speed, dtype=torch.bool),
        }
        accel, decel = self._adaptive_accel_mags(geometry)
        values, masks, labels = [], [], []
        for spec in self.get_route_prototype_specs():
            profile, status = self._build_route_prototype_profile(
                geometry, spec["lon_mode"], spec["lat_offset"], spec["accel_frac"], accel, decel,
            )
            values.append(profile.reshape(-1, self.config.steps, 2))
            masks.append(status["within_route"])
            labels.append(spec["label"])
        return FrenetPrototypes(torch.stack(values, dim=1), torch.stack(masks, dim=1), tuple(labels))
