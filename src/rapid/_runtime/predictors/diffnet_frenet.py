# Adapted for the bundled RAPID runtime. See the README for upstream attribution.
# Copyright (c) 2023, Zikang Zhou. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from typing import Any, Dict, Optional, Tuple
import warnings

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch
from torch_geometric.data import HeteroData

from rapid._runtime.metrics.min_ade import minJADE
from rapid._runtime.metrics.min_fde import minJFDE
from rapid._runtime.predictors.qcnet import QCNet
from rapid._runtime.modules.joint_diffusion_frenet import JointDiffusionFrenet
from rapid._runtime.utils import wrap_angle
from rapid.route_batch import (
    compute_focal_route_valid_mask,
    extract_route_batch,
    filter_focal_eval_mask_for_route_prior,
    find_focal_agent_indices,
    get_marginal_route_tensors,
    get_route_field,
    has_route_data,
)
import numpy as np


class DiffNetFrenet(pl.LightningModule):

    def __init__(self,
                 args,
                 **kwargs) -> None:
        super(DiffNetFrenet, self).__init__()
        self.save_hyperparameters()
        self.dataset = args.dataset
        self.input_dim = args.input_dim
        self.hidden_dim = args.hidden_dim
        self.output_dim = args.output_dim
        self.output_head = args.output_head
        self.num_historical_steps = args.num_historical_steps
        self.num_future_steps = args.num_future_steps
        self.num_modes = args.num_modes
        self.num_recurrent_steps = args.num_recurrent_steps
        self.num_freq_bands = args.num_freq_bands
        self.num_map_layers = args.num_map_layers
        self.num_agent_layers = args.num_agent_layers
        self.num_dec_layers = args.num_dec_layers
        self.num_heads = args.num_heads
        self.head_dim = args.head_dim
        self.dropout = args.dropout
        self.pl2pl_radius = args.pl2pl_radius
        self.time_span = args.time_span
        self.pl2a_radius = args.pl2a_radius
        self.a2a_radius = args.a2a_radius
        self.num_t2m_steps = args.num_t2m_steps
        self.pl2m_radius = args.pl2m_radius
        self.a2m_radius = args.a2m_radius
        self.lr = args.lr
        self.weight_decay = args.weight_decay
        self.T_max = args.T_max
        self.diff_type = args.diff_type
        self.sampling = args.sampling
        self.sampling_stride = args.sampling_stride
        self.num_diffusion_steps = args.num_diffusion_steps
        self.num_eval_samples = args.num_eval_samples
        self.path_pca_s_mean = args.path_pca_s_mean
        self.path_pca_VT_k = args.path_pca_VT_k
        self.path_pca_latent_mean = args.path_pca_latent_mean
        self.path_pca_latent_std = args.path_pca_latent_std
        self.s_mean = None
        self.VT_k = None
        self.latent_mean = None
        self.latent_std = None
        self.m_dim = args.m_dim
        self.use_frenet_target = bool(getattr(args, 'use_frenet_target', False))
        self.use_route_condition = bool(getattr(args, 'use_route_condition', False))
        self.frenet_latent_dim = int(getattr(args, 'frenet_latent_dim', 10))
        self.route_num_points = int(getattr(args, 'route_num_points', 48))
        self.route_horizon_m = float(getattr(args, 'route_horizon_m', 170.0))
        self.debug_frenet_prior = bool(getattr(args, 'debug_frenet_prior', False))
        self._frenet_prior_debug_count = 0
        self.prior_type = str(getattr(args, 'prior_type', 'qcnet'))
        self.route_prior_dt = float(getattr(args, 'route_prior_dt', 0.1))
        self.route_prior_min_speed = float(getattr(args, 'route_prior_min_speed', 0.5))
        self.route_prior_max_speed_straight = float(getattr(args, 'route_prior_max_speed_straight', 15.0))
        self.route_prior_max_speed_turn = float(getattr(args, 'route_prior_max_speed_turn', 8.0))
        self.route_prior_max_speed_uturn = float(getattr(args, 'route_prior_max_speed_uturn', 5.0))
        self.route_prior_use_current_lateral = bool(getattr(args, 'route_prior_use_current_lateral', True))
        self.route_prior_multi_speed = bool(getattr(args, 'route_prior_multi_speed', False))
        self.route_prior_profile_std = float(getattr(args, 'route_prior_profile_std', 0.7))
        self.route_prior_profile_mode = str(getattr(args, 'route_prior_profile_mode', 'repeat'))
        self.debug_route_prior = bool(getattr(args, 'debug_route_prior', False))
        self._route_prior_debug_count = 0
        if self.use_frenet_target:
            self.m_dim = self.frenet_latent_dim
            args.m_dim = self.frenet_latent_dim


        if self.diff_type != 'opd' or self.prior_type != 'route':
            raise ValueError('RAPID requires route-conditioned optimal-prior diffusion')
        if not (self.use_frenet_target and self.use_route_condition and self.route_prior_multi_speed
                and getattr(args, 'route_prior_multi_prototype', False)):
            raise ValueError('RAPID requires Frenet targets and multi-route prototype conditioning')
        self.check_param()

        self.qcnet = QCNet.load_from_checkpoint(checkpoint_path=args.qcnet_ckpt_path)
        self.qcnet.freeze()

        self.linear = nn.Linear(10,2)

        self.joint_diffusion = JointDiffusionFrenet(args=args)


        self.minJADE_frenet = minJADE(max_guesses=6)
        self.minJFDE_frenet = minJFDE(max_guesses=6)

        # self.automatic_optimization=False

    def add_extra_param(self, args):
        self.path_pca_V_k = args.path_pca_V_k
        self.V_k = None

        self.cond_norm = args.cond_norm
        self.prior_type = str(getattr(args, 'prior_type', getattr(self, 'prior_type', 'qcnet')))
        self.route_prior_dt = float(getattr(args, 'route_prior_dt', getattr(self, 'route_prior_dt', 0.1)))
        self.route_prior_min_speed = float(getattr(args, 'route_prior_min_speed', getattr(self, 'route_prior_min_speed', 0.5)))
        self.route_prior_max_speed_straight = float(
            getattr(args, 'route_prior_max_speed_straight', getattr(self, 'route_prior_max_speed_straight', 15.0))
        )
        self.route_prior_max_speed_turn = float(
            getattr(args, 'route_prior_max_speed_turn', getattr(self, 'route_prior_max_speed_turn', 8.0))
        )
        self.route_prior_max_speed_uturn = float(
            getattr(args, 'route_prior_max_speed_uturn', getattr(self, 'route_prior_max_speed_uturn', 5.0))
        )
        self.route_prior_use_current_lateral = bool(
            getattr(args, 'route_prior_use_current_lateral', getattr(self, 'route_prior_use_current_lateral', True))
        )
        self.route_prior_multi_speed = bool(
            getattr(args, 'route_prior_multi_speed', getattr(self, 'route_prior_multi_speed', False))
        )
        self.route_prior_profile_std = float(
            getattr(args, 'route_prior_profile_std', getattr(self, 'route_prior_profile_std', 0.7))
        )
        self.route_prior_profile_mode = str(
            getattr(args, 'route_prior_profile_mode', getattr(self, 'route_prior_profile_mode', 'repeat'))
        )
        self.debug_route_prior = bool(getattr(args, 'debug_route_prior', getattr(self, 'debug_route_prior', False)))


    def check_param(self):
        if self.sampling == 'ddpm':
            self.sampling_stride = 1
        elif self.sampling == 'ddim':
            self.sampling_stride = int(self.sampling_stride)
            if not 1 <= self.sampling_stride < self.num_diffusion_steps:
                raise ValueError("DDIM stride must be smaller than the diffusion schedule")
            if self.num_diffusion_steps % self.sampling_stride != 0:
                raise ValueError("Diffusion steps must be divisible by the DDIM stride")

    def forward(self, data: HeteroData):
        scene_enc = self.qcnet.encoder(data)
        x = torch.ones(32,10).to(scene_enc['x_a'].device)
        return self.linear(x)

    def normalize(self, original_data, mean, std):
        if original_data.dim() == 2:
            if mean.dim() == 1:
                return (original_data - mean.unsqueeze(0))/(std.unsqueeze(0)+0.1)
            if mean.dim() == 2:
                return (original_data - mean)/(std+0.1)
        elif original_data.dim() == 3:
            if mean.dim() == 1:
                return (original_data - mean.unsqueeze(0).unsqueeze(0))/(std.unsqueeze(0).unsqueeze(0)+0.1)
            if mean.dim() == 2:
                return (original_data - mean.unsqueeze(1))/(std.unsqueeze(1)+0.1)
        else:
            raise ValueError('normalized data should 2-dimensional or 3-dimensional.')

    def unnormalize(self, original_data, mean, std):
        if original_data.dim() == 2:
            if mean.dim() == 1:
                return original_data*(std.unsqueeze(0)+0.1) + mean.unsqueeze(0)
            if mean.dim() == 2:
                return original_data*(std+0.1) + mean
        elif original_data.dim() == 3:
            if mean.dim() == 1:
                return original_data * (std.unsqueeze(0).unsqueeze(0)+0.1) + mean.unsqueeze(0).unsqueeze(0)
            if mean.dim() == 2:
                return original_data * (std.unsqueeze(1)+0.1) + mean.unsqueeze(1)
        else:
            raise ValueError('normalized data should 2-dimensional or 3-dimensional.')

    def _load_pca_tensors(self, device: torch.device) -> None:
        if self.s_mean is not None:
            return
        s_mean = np.load(self.path_pca_s_mean)
        self.s_mean = torch.tensor(s_mean).to(device)
        if self.s_mean.dim() == 1:
            self.s_mean = self.s_mean.unsqueeze(0)
        VT_k = np.load(self.path_pca_VT_k)
        self.VT_k = torch.tensor(VT_k).to(device)
        if self.path_pca_V_k != 'none':
            V_k = np.load(self.path_pca_V_k)
            self.V_k = torch.tensor(V_k).to(device)
        else:
            self.V_k = self.VT_k.transpose(0, 1)
        latent_mean = np.load(self.path_pca_latent_mean)
        self.latent_mean = torch.tensor(latent_mean).to(device)
        latent_std = np.load(self.path_pca_latent_std) * 2
        self.latent_std = torch.tensor(latent_std).to(device)

    def _encode_x_frenet_to_latent(self, x_frenet: torch.Tensor) -> torch.Tensor:
        """PCA-encode interleaved Frenet vectors [delta_s, d, ...]."""
        s_mean_flat = self.s_mean.reshape(-1)
        if x_frenet.dim() == 2:
            return torch.matmul(x_frenet - s_mean_flat, self.VT_k)
        centered = x_frenet - s_mean_flat.view(1, 1, -1)
        return torch.matmul(centered, self.VT_k)

    def _decode_latent_to_x_frenet(self, latent: torch.Tensor) -> torch.Tensor:
        s_mean_flat = self.s_mean.reshape(-1)
        if latent.dim() == 2:
            return torch.matmul(latent, self.V_k) + s_mean_flat
        flat = latent.reshape(-1, latent.size(-1))
        x_frenet = torch.matmul(flat, self.V_k) + s_mean_flat
        return x_frenet.reshape(*latent.shape[:-1], -1)


    @staticmethod
    def expand_route_prior_profiles_for_sampling(
        profile_means: torch.Tensor,
        profile_stds: torch.Tensor,
        speed_scales: torch.Tensor,
        num_samples: int,
        profile_mode: str = 'repeat',
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Map K speed profiles to per-sample OPD mean/std.

        Returns:
            mean: [B, num_samples, D] or [B, D] for mixture
            std: same shape convention as mean before sample_opd broadcast
            profile_ids: [num_samples]
            speed_scales_per_sample: [num_samples]
        """
        if profile_means.dim() != 3:
            raise ValueError(f'profile_means must be [B, K, D], got {tuple(profile_means.shape)}')
        device = profile_means.device
        batch_size, num_profiles, _ = profile_means.shape
        speed_scales = speed_scales.to(device=device, dtype=profile_means.dtype)
        if speed_scales.numel() != num_profiles:
            raise ValueError(
                f'speed_scales length {speed_scales.numel()} != num_profiles {num_profiles}'
            )

        mode = str(profile_mode).lower()
        if mode == 'mixture':
            mean = profile_means.mean(dim=1)
            std = torch.ones(batch_size, profile_means.size(-1), device=device, dtype=profile_means.dtype)
            std = std * profile_stds[:, 0, :]
            profile_ids = torch.zeros(num_samples, device=device, dtype=torch.long)
            speed_scales_per_sample = speed_scales[profile_ids]
            return mean, std, profile_ids, speed_scales_per_sample

        if mode != 'repeat':
            raise ValueError(f'unsupported route_prior_profile_mode={profile_mode!r}; expected repeat|mixture')

        profile_ids = torch.arange(num_samples, device=device, dtype=torch.long) % num_profiles
        mean = profile_means[:, profile_ids, :]
        std = profile_stds[:, profile_ids, :]
        speed_scales_per_sample = speed_scales[profile_ids]
        return mean, std, profile_ids, speed_scales_per_sample

    def resolve_opd_mean_std(
        self,
        batch: dict,
        num_samples: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Resolve OPD mean/std, expanding multi-speed profiles when present."""
        mean = batch['mean']
        std = batch['std']
        profile_means = batch.get('route_profile_means')
        if profile_means is None:
            return mean, std, None, None

        speed_scales = batch['route_prior_speed_scales']
        profile_mode = batch.get('route_prior_profile_mode', 'repeat')
        mean, std, profile_ids, speed_scales_per_sample = self.expand_route_prior_profiles_for_sampling(
            profile_means,
            batch['route_profile_stds'],
            speed_scales,
            num_samples,
            profile_mode,
        )
        return mean, std, profile_ids, speed_scales_per_sample

    def _compute_route_prior_geometry(
        self,
        data,
        focal_indices: torch.Tensor,
        eval_mask_focal: torch.Tensor,
        num_future_steps: int,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        agent = data['agent']
        eval_agent_idx = focal_indices[eval_mask_focal]
        device = agent['position'].device
        batch_size = int(eval_agent_idx.numel())
        num_steps = int(num_future_steps)
        eps = 1e-6

        (
            _,
            _,
            _,
            route_points,
            route_s,
            route_mask,
            has_route,
            _history_s0,
            use_dense,
        ) = get_marginal_route_tensors(
            data,
            focal_indices,
            eval_mask_focal,
            prefer_dense=True,
            device=device,
        )

        route_valid = has_route & (route_mask.sum(dim=-1) >= 2)
        if batch_size == 0:
            raise ValueError('route prior requires at least one eval focal agent')
        if not bool(route_valid.all()):
            invalid = int((~route_valid).sum().item())
            msg = (
                f'{invalid}/{batch_size} eval samples lack valid route for route prior '
                f'(has_route & >=2 route points required)'
            )
            if self.prior_type == 'route' and not bool(route_valid.any()):
                raise ValueError(msg)
            warnings.warn(f'{msg}; falling back to zero prior for invalid samples', stacklevel=2)

        hist_step = self.num_historical_steps
        pos_hist = agent['position'][eval_agent_idx, :hist_step, :2]
        dt = float(self.route_prior_dt)
        v_vec = (pos_hist[:, -1] - pos_hist[:, -2]) / max(dt, eps)

        a = route_points[:, 0, :]
        b = route_points[:, 1, :]
        seg0 = b - a
        seg0_len = seg0.norm(dim=-1).clamp_min(eps)
        route_tangent0 = seg0 / seg0_len.unsqueeze(-1)
        v0_s = (v_vec * route_tangent0).sum(dim=-1).clamp_min(0.0)

        valid_last_idx = route_mask.long().sum(dim=-1).clamp(min=2) - 1
        batch_idx = torch.arange(batch_size, device=device)
        prev_idx = (valid_last_idx - 1).clamp_min(0)
        end_seg = route_points[batch_idx, valid_last_idx] - route_points[batch_idx, prev_idx]
        h_start = torch.atan2(seg0[:, 1], seg0[:, 0])
        h_end = torch.atan2(end_seg[:, 1], end_seg[:, 0])
        heading_change = wrap_angle(h_end - h_start).abs()

        pi_sixth = float(torch.pi / 6.0)
        two_pi_third = float(2.0 * torch.pi / 3.0)
        v_max = torch.full((batch_size,), self.route_prior_max_speed_straight, device=device)
        turn_mask = (heading_change >= pi_sixth) & (heading_change < two_pi_third)
        uturn_mask = heading_change >= two_pi_third
        v_max = torch.where(turn_mask, torch.full_like(v_max, self.route_prior_max_speed_turn), v_max)
        v_max = torch.where(uturn_mask, torch.full_like(v_max, self.route_prior_max_speed_uturn), v_max)

        origin = torch.zeros(batch_size, 2, device=device, dtype=route_points.dtype)
        diff = origin - a
        cross = seg0[:, 0] * diff[:, 1] - seg0[:, 1] * diff[:, 0]
        d0 = cross / seg0_len

        route_s_start = route_s[:, 0]
        route_s_end = route_s[batch_idx, valid_last_idx]
        route_remaining = (route_s_end - route_s_start).clamp_min(0.0)

        if self.route_prior_use_current_lateral:
            decay = torch.linspace(1.0, 0.0, num_steps, device=device, dtype=route_points.dtype)
            d_profile = d0.unsqueeze(1) * decay.unsqueeze(0)
        else:
            d_profile = torch.zeros(batch_size, num_steps, device=device, dtype=route_points.dtype)

        geometry = {
            'route_points': route_points,
            'route_valid': route_valid,
            'v0_s': v0_s,
            'v_max': v_max,
            'd_profile': d_profile,
            'route_remaining': route_remaining,
            'heading_change': heading_change,
            'using_dense_route': torch.tensor(float(use_dense), device=device),
            'num_steps': num_steps,
            'batch_size': batch_size,
            'device': device,
            'dtype': route_points.dtype,
        }
        return geometry, route_valid


    def _uniform_mmscore(self, batch_size: int, device: torch.device) -> torch.Tensor:
        score = 1.0 / float(self.num_modes)
        return torch.full((batch_size, self.num_modes), score, device=device)


    @staticmethod
    def _find_focal_agent_indices(agent_data) -> torch.Tensor:
        return find_focal_agent_indices(agent_data)

    @staticmethod
    def _eval_focal_routes_valid(
        data,
        focal_indices: torch.Tensor,
        eval_mask_focal: torch.Tensor,
        *,
        device: Optional[torch.device] = None,
    ) -> bool:
        route_valid = compute_focal_route_valid_mask(
            data,
            focal_indices,
            prefer_dense=True,
            device=device,
        )
        return bool((~eval_mask_focal | route_valid).all())

    def _extract_route_batch(self, data, device: torch.device):
        return extract_route_batch(data, device)

    def training_step(self, data, batch_idx):
        if isinstance(data, Batch):
            data['agent']['av_index'] += data['agent']['ptr'][:-1]
        return self._training_step_frenet(data, batch_idx)

    def _prepare_frenet_diffusion_batch(
        self,
        data,
        *,
        qcnet_outputs: Optional[Tuple[Any, Dict[str, torch.Tensor]]] = None,
    ) -> Optional[dict]:
        """Build Frenet diffusion tensors for valid focal agents only.

        Returned tensors (target_mode, marginal_mode, mean, std, marg_mean,
        marg_std, mmscore) are already filtered to valid focal agents with shape
        [num_valid_focal, ...]. Do NOT index them again with eval_mask_focal.
        Use eval_mask_focal only when slicing per-focal fields such as
        focal_indices, route lookup, or pi[focal_indices][eval_mask_focal].
        """
        reg_mask = data['agent']['predict_mask'][:, self.num_historical_steps:]
        if qcnet_outputs is None:
            pred, scene_enc = self.qcnet(data)
        else:
            pred, scene_enc = qcnet_outputs
        pi = pred['pi']

        agent = data['agent']
        if not has_route_data(data):
            return None

        focal_indices = self._find_focal_agent_indices(agent)
        target_latent = get_route_field(data, 'target_frenet_latent', focal_indices=focal_indices)
        if target_latent is None:
            return None
        has_frenet_target = get_route_field(data, 'has_frenet_target', focal_indices=focal_indices)
        if has_frenet_target is None:
            has_frenet_target = torch.ones(focal_indices.numel(), dtype=torch.bool, device=target_latent.device)

        eval_mask_focal = (
            (agent['category'][focal_indices] >= 2)
            & has_frenet_target
            & reg_mask[focal_indices, -1]
            & reg_mask[focal_indices, 0]
        )
        eval_mask_focal = filter_focal_eval_mask_for_route_prior(
            data,
            focal_indices,
            eval_mask_focal,
            prefer_dense=True,
            min_route_points=2,
            device=target_latent.device,
        )
        if not bool(eval_mask_focal.any()):
            return None

        target_mode_raw = target_latent[eval_mask_focal]
        self._load_pca_tensors(target_mode_raw.device)
        if not self._eval_focal_routes_valid(data, focal_indices, eval_mask_focal, device=target_mode_raw.device):
            warnings.warn('skipping batch: eval focal agents include invalid routes', stacklevel=2)
            return None
        target_mode = self.normalize(target_mode_raw, self.latent_mean, self.latent_std)
        route_prior_profile_mode = self.route_prior_profile_mode
        route_profile_means, route_profile_stds, profile_debugs, route_prior_speed_scales = (
            self._compute_multi_speed_route_prior_frenet_latent(
                data,
                focal_indices,
                eval_mask_focal,
                self.num_future_steps,
            )
        )
        if route_prior_profile_mode == 'mixture':
            mean = route_profile_means.mean(dim=1)
            std = torch.ones_like(mean) * float(self.route_prior_profile_std)
        else:
            mean = route_profile_means[:, 0, :]
            std = torch.ones_like(mean) * float(self.route_prior_profile_std)
        marginal_mode = route_profile_means
        if self.debug_route_prior:
            self._maybe_debug_multi_speed_route_prior(
                route_profile_means=route_profile_means,
                route_profile_stds=route_profile_stds,
                speed_scales=route_prior_speed_scales,
                profile_debugs=profile_debugs,
            )
        mmscore = self._uniform_mmscore(target_mode_raw.size(0), mean.device)

        marg_mean = mean
        marg_std = std

        if self.cond_norm == 1:
            marginal_mode = self.normalize(marginal_mode, marg_mean, marg_std)
            target_mode = self.normalize(target_mode, marg_mean, marg_std)
            mean = torch.zeros_like(marg_mean)
            std = torch.ones_like(marg_std)

        focal_eval_mask = torch.zeros(agent['num_nodes'], dtype=torch.bool, device=agent['category'].device)
        focal_eval_mask[focal_indices[eval_mask_focal]] = True

        return {
            'scene_enc': scene_enc,
            'pi': pi,
            'gt': agent['target'][..., :self.output_dim],
            'reg_mask': reg_mask,
            'agent': agent,
            'focal_indices': focal_indices,
            'eval_mask_focal': eval_mask_focal,
            'focal_eval_mask': focal_eval_mask,
            'target_mode': target_mode,
            'target_mode_raw': target_mode_raw,
            'marginal_mode': marginal_mode,
            'mean': mean,
            'std': std,
            'marg_mean': marg_mean,
            'marg_std': marg_std,
            'mmscore': mmscore,
            'prior_type': 'route',
            'route_profile_means': route_profile_means,
            'route_profile_stds': route_profile_stds,
            'route_prior_speed_scales': route_prior_speed_scales,
            'route_prior_profile_mode': route_prior_profile_mode,
        }

    def _compute_frenet_diffusion_loss(self, data):
        if not has_route_data(data):
            raise KeyError('route/Frenet fields missing; use baked v3 processed pkls or enable dataset route attach')

        batch = self._prepare_frenet_diffusion_batch(data)
        if batch is None:
            return None

        return self.joint_diffusion.get_loss(
            batch['target_mode'],
            data=data,
            scene_enc=batch['scene_enc'],
            mean=batch['mean'],
            std=batch['std'],
            mm=batch['marginal_mode'],
            mmscore=batch['mmscore'],
            eval_mask=batch['focal_eval_mask'],
        )

    def _log_frenet_batch_quality(self, data, batch_idx: int, loss_is_valid: bool) -> None:
        if not self.use_frenet_target:
            return
        agent = data['agent']
        focal_indices = self._find_focal_agent_indices(agent)
        batch_size = max(int(focal_indices.numel()), 1)
        has_route = get_route_field(data, 'has_route', focal_indices=focal_indices)
        if has_route is not None:
            has_route_ratio = has_route.float().mean()
            self.log(
                'train/has_route_ratio',
                has_route_ratio,
                on_step=True,
                on_epoch=True,
                batch_size=batch_size,
            )
        has_frenet_target = get_route_field(data, 'has_frenet_target', focal_indices=focal_indices)
        if has_frenet_target is not None:
            has_frenet_ratio = has_frenet_target.float().mean()
            self.log(
                'train/has_frenet_target_ratio',
                has_frenet_ratio,
                on_step=True,
                on_epoch=True,
                batch_size=batch_size,
            )
        valid_loss_count = torch.tensor(float(loss_is_valid), device=agent['position'].device)
        self.log(
            'train/valid_loss_count',
            valid_loss_count,
            on_step=True,
            on_epoch=True,
            batch_size=batch_size,
        )
        if self.debug_frenet_prior and batch_idx % 50 == 0:
            hr = float(has_route.float().mean()) if has_route is not None else -1.0
            hf = float(has_frenet_target.float().mean()) if has_frenet_target is not None else -1.0
            print(
                f'[frenet_batch] step={batch_idx} has_route_ratio={hr:.3f} '
                f'has_frenet_target_ratio={hf:.3f} valid_loss={loss_is_valid}'
            )

    def _training_step_frenet(self, data, batch_idx: int):
        loss = self._compute_frenet_diffusion_loss(data)
        loss_is_valid = loss is not None
        self._log_frenet_batch_quality(data, batch_idx, loss_is_valid)
        if loss is None:
            return torch.zeros((), device=data['agent']['position'].device, requires_grad=True)

        self.log('train_loss', loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=1)
        return loss

    def _validation_step_frenet(self, data, batch_idx: int):
        """Validate Frenet diffusion loss and decode samples to XY for ADE/FDE."""

        batch = self._prepare_frenet_diffusion_batch(data)
        if batch is None:
            return None

        agent = batch['agent']
        focal_indices = batch['focal_indices']
        eval_mask_focal = batch['eval_mask_focal']

        loss = self.joint_diffusion.get_loss(
            batch['target_mode'],
            data=data,
            scene_enc=batch['scene_enc'],
            mean=batch['mean'],
            std=batch['std'],
            mm=batch['marginal_mode'],
            mmscore=batch['mmscore'],
            eval_mask=batch['focal_eval_mask'],
        )
        self.log(
            'val_loss_frenet',
            loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            batch_size=1,
            sync_dist=True,
        )

        gt_eval = batch['gt'][focal_indices][eval_mask_focal]
        valid_mask_eval = batch['reg_mask'][focal_indices][eval_mask_focal]
        pi_eval = F.softmax(batch['pi'][focal_indices][eval_mask_focal], dim=-1)
        batch_agent_idx = agent['batch'][focal_indices][eval_mask_focal]

        self.joint_diffusion.eval()
        with torch.no_grad():
            (
                _,
                _,
                _,
                route_points,
                route_s,
                route_mask,
                _,
                history_s0,
                _,
            ) = get_marginal_route_tensors(
                data,
                focal_indices,
                eval_mask_focal,
                prefer_dense=True,
                device=batch['target_mode'].device,
            )

            sample_mean, sample_std, _, _ = self.resolve_opd_mean_std(batch, self.num_eval_samples)
            pred_modes = self.joint_diffusion.sample(
                self.num_eval_samples,
                data=data,
                scene_enc=batch['scene_enc'],
                mean=sample_mean,
                std=sample_std,
                mm=batch['marginal_mode'],
                mmscore=batch['mmscore'],
                sampling=self.sampling,
                stride=self.sampling_stride,
                eval_mask=batch['focal_eval_mask'],
            )

            if self.cond_norm:
                unnorm_mean = sample_mean if batch.get('route_profile_means') is not None else batch['marg_mean']
                unnorm_std = sample_std if batch.get('route_profile_means') is not None else batch['marg_std']
                pred_modes = self.unnormalize(pred_modes, unnorm_mean, unnorm_std)

            rec_traj = self.joint_diffusion.frenet_lat2xy(
                pred_modes,
                self.V_k,
                self.s_mean,
                self.latent_mean,
                self.latent_std,
                history_s0=history_s0,
                route_points=route_points,
                route_s=route_s,
                route_mask=route_mask,
                unnormalize_fn=self.unnormalize,
                num_future_steps=self.num_future_steps,
            )

        self.minJADE_frenet.update(
            batch_agent_idx=batch_agent_idx,
            pred=rec_traj,
            target=gt_eval,
            prob=pi_eval,
            valid_mask=valid_mask_eval,
        )
        self.log(
            'val_minJADE_frenet',
            self.minJADE_frenet,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            batch_size=len(data['scenario_id']),
            sync_dist=True,
        )

        self.minJFDE_frenet.update(
            batch_agent_idx=batch_agent_idx,
            pred=rec_traj,
            target=gt_eval,
            prob=pi_eval,
            valid_mask=valid_mask_eval,
        )
        self.log(
            'val_minJFDE_frenet',
            self.minJFDE_frenet,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            batch_size=len(data['scenario_id']),
            sync_dist=True,
        )

        return loss


    def validation_step(self, data, batch_idx):
        if isinstance(data, Batch):
            data['agent']['av_index'] += data['agent']['ptr'][:-1]
        return self._validation_step_frenet(data, batch_idx)


    def configure_optimizers(self):
        decay = set()
        no_decay = set()
        whitelist_weight_modules = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.MultiheadAttention, nn.LSTM,
                                    nn.LSTMCell, nn.GRU, nn.GRUCell)
        blacklist_weight_modules = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.LayerNorm, nn.Embedding)
        for module_name, module in self.named_modules():
            for param_name, param in module.named_parameters():
                full_param_name = '%s.%s' % (module_name, param_name) if module_name else param_name
                if 'bias' in param_name:
                    no_decay.add(full_param_name)
                elif 'weight' in param_name:
                    if isinstance(module, whitelist_weight_modules):
                        decay.add(full_param_name)
                    elif isinstance(module, blacklist_weight_modules):
                        no_decay.add(full_param_name)
                elif not ('weight' in param_name or 'bias' in param_name):
                    no_decay.add(full_param_name)
        param_dict = {param_name: param for param_name, param in self.named_parameters()}
        inter_params = decay & no_decay
        union_params = decay | no_decay
        assert len(inter_params) == 0
        assert len(param_dict.keys() - union_params) == 0

        optim_groups = [
            {"params": [param_dict[param_name] for param_name in sorted(list(decay))],
             "weight_decay": self.weight_decay},
            {"params": [param_dict[param_name] for param_name in sorted(list(no_decay))],
             "weight_decay": 0.0},
        ]

        optimizer = torch.optim.AdamW(optim_groups, lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=self.T_max, eta_min=0.0)
        return [optimizer], [scheduler]


    @staticmethod
    def add_model_specific_args(parent_parser):
        parser = parent_parser.add_argument_group('QCNet')
        parser.add_argument('--dataset', type=str, default="argoverse_v2")
        parser.add_argument('--input_dim', type=int, default=2)
        parser.add_argument('--hidden_dim', type=int, default=128)
        parser.add_argument('--output_dim', type=int, default=2)
        parser.add_argument('--output_head', action='store_true')
        parser.add_argument('--num_historical_steps', type=int, default=50)
        parser.add_argument('--num_future_steps', type=int, default=60)
        parser.add_argument('--num_modes', type=int, default=6)
        parser.add_argument('--num_recurrent_steps', type=int, default=3)
        parser.add_argument('--num_freq_bands', type=int, default=64)
        parser.add_argument('--num_map_layers', type=int, default=1)
        parser.add_argument('--num_agent_layers', type=int, default=2)
        parser.add_argument('--num_dec_layers', type=int, default=2)
        parser.add_argument('--num_heads', type=int, default=8)
        parser.add_argument('--head_dim', type=int, default=16)
        parser.add_argument('--dropout', type=float, default=0.1)
        parser.add_argument('--pl2pl_radius', type=float, default=150)
        parser.add_argument('--time_span', type=int, default=10)
        parser.add_argument('--pl2a_radius', type=float, default=50)
        parser.add_argument('--a2a_radius', type=float, default=50)
        parser.add_argument('--num_t2m_steps', type=int, default=30)
        parser.add_argument('--pl2m_radius', type=float, default=150)
        parser.add_argument('--a2m_radius', type=float, default=150)
        parser.add_argument('--lr', type=float, default=0.005)
        parser.add_argument('--weight_decay', type=float, default=1e-4)
        parser.add_argument('--T_max', type=int, default=30)
        parser.add_argument('--qcnet_ckpt_path', type=str, default=None)
        parser.add_argument('--num_denoiser_layers', type=int, default=3)
        parser.add_argument('--num_diffusion_steps', type=int, default=100)
        parser.add_argument('--beta_1', type=float, default=0.0001)
        parser.add_argument('--beta_T', type=float, default=0.05)
        parser.add_argument('--diff_type', choices=['opd'], default='opd')
        parser.add_argument('--sampling', choices=['ddpm','ddim'], default='ddim')
        parser.add_argument('--sampling_stride', type = int, default = 10)
        parser.add_argument('--num_eval_samples', type = int, default = 6)
        parser.add_argument('--path_pca_s_mean', type = str,default=None)
        parser.add_argument('--path_pca_VT_k', type = str,default=None)
        parser.add_argument('--path_pca_latent_mean', type = str,default=None)
        parser.add_argument('--path_pca_latent_std', type = str,default=None)
        parser.add_argument('--m_dim', type = int,default = 10)

        parser.add_argument('--use_frenet_target', action='store_true', default=False)
        parser.add_argument('--use_route_condition', action='store_true', default=False)
        parser.add_argument('--route_encoder_type', type=str, default='lstm')
        parser.add_argument('--route_num_points', type=int, default=48)
        parser.add_argument('--route_horizon_m', type=float, default=170.0)
        parser.add_argument('--route_embed_size', type=int, default=64)
        parser.add_argument('--route_lstm_layers', type=int, default=1)
        parser.add_argument('--frenet_latent_dim', type=int, default=10)
        parser.add_argument('--route_input_dim', type=int, default=2)
        parser.add_argument('--debug_frenet_prior', action='store_true', default=False)

        parser.add_argument('--prior_type', type=str, default='route', choices=['route'], help='Route-conditioned OPD prior')
        parser.add_argument('--route_prior_dt', type=float, default=0.1)
        parser.add_argument('--route_prior_min_speed', type=float, default=0.5)
        parser.add_argument('--route_prior_max_speed_straight', type=float, default=15.0)
        parser.add_argument('--route_prior_max_speed_turn', type=float, default=8.0)
        parser.add_argument('--route_prior_max_speed_uturn', type=float, default=5.0)
        parser.add_argument('--route_prior_multi_speed', action='store_true', default=False,
                            help='Enable the route-prototype profile expansion')
        parser.add_argument('--route_prior_profile_std', type=float, default=0.7,
                            help='Per-profile OPD std in normalized latent space when multi_speed is enabled')
        parser.add_argument('--route_prior_profile_mode', type=str, default='repeat',
                            choices=['repeat', 'mixture'],
                            help='repeat: round-robin assign profiles to samples; mixture: average profiles')
        parser.add_argument('--route_prior_use_current_lateral', action='store_true', default=True)
        parser.add_argument('--no_route_prior_use_current_lateral', action='store_false',
                            dest='route_prior_use_current_lateral')
        parser.add_argument('--debug_route_prior', action='store_true', default=False)

        return parent_parser
