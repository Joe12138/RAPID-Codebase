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
import math
from typing import Dict, Mapping, Optional
import torch
import torch.nn as nn
from torch_cluster import radius
from torch_cluster import radius_graph
from torch_geometric.data import Batch
from torch_geometric.data import HeteroData

from rapid._runtime.layers import AttentionLayer
from rapid._runtime.layers import FourierEmbedding
from rapid._runtime.utils import angle_between_2d_vectors
from rapid._runtime.utils import bipartite_dense_to_sparse
from rapid._runtime.utils import weight_init
from rapid._runtime.utils import wrap_angle
import numpy as np

from rapid.route_encoder import RouteEncoder
from rapid.frenet import decode_x_frenet_to_xy_torch
from rapid.route_batch import (
    find_focal_agent_indices,
    get_route_field_for_agent_eval_mask,
    has_route_data,
)


from rapid.sampling import sample_opd


class JointDiffusionFrenet(nn.Module):
    sample = sample_opd

    def __init__(self, args):
        super().__init__()
        self.diff_type = args.diff_type
        self.use_route_condition = bool(getattr(args, 'use_route_condition', False))
        self.net = DenoiserFrenet(
            dataset=args.dataset,
            input_dim=args.input_dim,
            hidden_dim=args.hidden_dim,
            output_dim=args.output_dim,
            output_head=args.output_head,
            num_historical_steps=args.num_historical_steps,
            num_future_steps=args.num_future_steps,
            num_samples=6,
            num_recurrent_steps=args.num_recurrent_steps,
            num_t2m_steps=args.num_t2m_steps,
            pl2m_radius=args.pl2m_radius,
            a2m_radius=args.a2m_radius,
            num_freq_bands=args.num_freq_bands,
            num_layers=args.num_denoiser_layers,
            num_heads=args.num_heads,
            head_dim=args.head_dim,
            dropout=args.dropout,
            diff_type=args.diff_type,
            m_dim=args.m_dim,
            use_route_condition=bool(getattr(args, 'use_route_condition', False)),
            route_embed_size=int(getattr(args, 'route_embed_size', 64)),
            route_lstm_layers=int(getattr(args, 'route_lstm_layers', 1)),
            route_input_dim=int(getattr(args, 'route_input_dim', 2)),
            use_joint_denoising=bool(getattr(args, 'use_joint_denoising', True)),
        )

        self.var_sched = VarianceSchedule(
                num_steps = args.num_diffusion_steps,
                beta_1 = args.beta_1,
                beta_T = args.beta_T,
                mode = 'linear'
            )


    def get_loss(self,
                 m,
                 data: HeteroData,
                 scene_enc: Mapping[str, torch.Tensor],
                 mean = None,
                 std = None,
                 mm = None,
                 mmscore = None,
                 eval_mask = None) -> Dict[str, torch.Tensor]:
        # m: [num_agents, d_latent]

        x_0 = m

        device = m.device
        num_agents = data['agent']['position'][eval_mask].size(0)
        batch_idx = data['agent']['batch'][eval_mask]
        num_scenes = batch_idx[-1].item()+1

        t = torch.tensor(self.var_sched.uniform_sample_t(num_scenes)).to(device).unsqueeze(0).repeat(num_agents,1)
        t = t[torch.arange(num_agents), batch_idx]
        alpha_bar = self.var_sched.alpha_bars[t][:,None].to(device)
        beta = self.var_sched.betas[t][:,None].to(device)

        c0 = torch.sqrt(alpha_bar)
        c1 = torch.sqrt(1 - alpha_bar)

        e_rand = torch.randn_like(x_0).to(device) * std

        x_t = c0 * x_0 + c1 * e_rand

        g_theta = self.net(x_t, beta, data, scene_enc, num_samples = 1, mm = mm, mmscore = mmscore, eval_mask=eval_mask).squeeze(1)

        loss = ((e_rand- g_theta) ** 2).mean()

        return loss


    def frenet_lat2xy(
        self,
        latent: torch.Tensor,
        V_k: torch.Tensor,
        s_mean: torch.Tensor,
        latent_mean: torch.Tensor,
        latent_std: torch.Tensor,
        history_s0: torch.Tensor,
        route_points: torch.Tensor,
        route_s: torch.Tensor,
        route_mask: Optional[torch.Tensor],
        unnormalize_fn,
        num_future_steps: int,
    ) -> torch.Tensor:
        """Decode diffusion latent -> Frenet vector -> agent-local XY via oracle route."""
        unnorm_latent = unnormalize_fn(latent, latent_mean, latent_std)
        s_mean_flat = s_mean.reshape(-1)
        if unnorm_latent.dim() == 2:
            x_frenet = torch.matmul(unnorm_latent, V_k) + s_mean_flat
            x_frenet = x_frenet.reshape(unnorm_latent.size(0), num_future_steps * 2)
        else:
            flat = unnorm_latent.reshape(-1, unnorm_latent.size(-1))
            x_frenet = torch.matmul(flat, V_k) + s_mean_flat
            x_frenet = x_frenet.reshape(*unnorm_latent.shape[:-1], num_future_steps * 2)
        return decode_x_frenet_to_xy_torch(
            x_frenet,
            history_s0,
            route_points,
            route_s,
            route_mask,
        )


class DenoiserFrenet(nn.Module):

    def __init__(self,
                 dataset: str,
                 input_dim: int,
                 hidden_dim: int,
                 output_dim: int,
                 output_head: bool,
                 num_historical_steps: int,
                 num_future_steps: int,
                 num_samples: int,
                 num_recurrent_steps: int,
                 num_t2m_steps: Optional[int],
                 pl2m_radius: float,
                 a2m_radius: float,
                 num_freq_bands: int,
                 num_layers: int,
                 num_heads: int,
                 head_dim: int,
                 dropout: float,
                 diff_type: str,
                 m_dim: int,
                 use_route_condition: bool = False,
                 route_embed_size: int = 64,
                 route_lstm_layers: int = 1,
                 route_input_dim: int = 2,
                 use_joint_denoising: bool = True) -> None:
        super(DenoiserFrenet, self).__init__()
        self.dataset = dataset
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.output_head = output_head
        self.num_historical_steps = num_historical_steps
        self.num_future_steps = num_future_steps
        self.num_samples = num_samples
        self.num_recurrent_steps = num_recurrent_steps
        self.num_t2m_steps = num_t2m_steps if num_t2m_steps is not None else num_historical_steps
        self.pl2m_radius = pl2m_radius
        self.a2m_radius = a2m_radius
        self.num_freq_bands = num_freq_bands
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dropout = dropout
        self.diff_type = diff_type
        self.m_dim = m_dim
        self.use_route_condition = use_route_condition
        # Default True preserves the original Full RAPID graph exactly.  The
        # independent ablation keeps every conditioning path but replaces only
        # noisy-future inter-agent m2m edges with per-agent self edges.
        self.use_joint_denoising = bool(use_joint_denoising)

        input_dim_r_t = 4
        input_dim_r_pl2m = 3
        input_dim_r_a2m = 3

        self.proj_in = nn.Linear(self.m_dim, self.hidden_dim)
        self.proj_in_mm = nn.Linear(self.m_dim, self.hidden_dim)

        self.proj_out = nn.Linear(self.hidden_dim, self.m_dim)

        self.r_t2m_emb = FourierEmbedding(input_dim=input_dim_r_t, hidden_dim=hidden_dim, num_freq_bands=num_freq_bands)
        self.r_pl2m_emb = FourierEmbedding(input_dim=input_dim_r_pl2m, hidden_dim=hidden_dim,
                                           num_freq_bands=num_freq_bands)
        self.r_a2m_emb = FourierEmbedding(input_dim=input_dim_r_a2m, hidden_dim=hidden_dim,
                                          num_freq_bands=num_freq_bands)

        noise_dim = 1
        self.noise_emb = FourierEmbedding(input_dim=noise_dim, hidden_dim=hidden_dim,
                                          num_freq_bands=num_freq_bands)

        # score_dim = 1
        # self.score_emb = FourierEmbedding(input_dim=score_dim, hidden_dim=hidden_dim,
        #                                   num_freq_bands=num_freq_bands)

        self.t2m_propose_attn_layers = nn.ModuleList(
            [AttentionLayer(hidden_dim=hidden_dim, num_heads=num_heads, head_dim=head_dim, dropout=dropout,
                            bipartite=True, has_pos_emb=True) for _ in range(num_layers)]
        )
        self.pl2m_propose_attn_layers = nn.ModuleList(
            [AttentionLayer(hidden_dim=hidden_dim, num_heads=num_heads, head_dim=head_dim, dropout=dropout,
                            bipartite=True, has_pos_emb=True) for _ in range(num_layers)]
        )
        self.a2m_propose_attn_layers = nn.ModuleList(
            [AttentionLayer(hidden_dim=hidden_dim, num_heads=num_heads, head_dim=head_dim, dropout=dropout,
                            bipartite=True, has_pos_emb=True) for _ in range(num_layers)]
        )
        self.m2m_propose_attn_layer = nn.ModuleList(
            [AttentionLayer(hidden_dim=hidden_dim, num_heads=num_heads, head_dim=head_dim, dropout=dropout,
                            bipartite=True, has_pos_emb=True) for _ in range(num_layers)]
        )
        # self.ms2m_propose_attn_layer = nn.ModuleList(
        #     [AttentionLayer(hidden_dim=hidden_dim, num_heads=num_heads, head_dim=head_dim, dropout=dropout,
        #                     bipartite=False, has_pos_emb=False) for _ in range(num_layers)]
        # )


        # self.mlp1 = MyMLP(d_in = hidden_dim, d_h = hidden_dim, d_out = hidden_dim)
        # self.mlp2 = MyMLP(d_in = hidden_dim, d_h = hidden_dim, d_out = hidden_dim)
        # self.linear1 = nn.Linear(hidden_dim*3,hidden_dim)
        # self.linear2 = nn.Linear(hidden_dim*3,hidden_dim)
        # self.to_out = MyMLP(d_in = hidden_dim, d_h = hidden_dim, d_out = hidden_dim)

        self.mlp1 = SkipMLP(d_model=hidden_dim)
        self.mlp2 = SkipMLP(d_model=hidden_dim)
        self.linear1 = nn.Linear(hidden_dim*3,hidden_dim)
        self.linear2 = nn.Linear(hidden_dim*3,hidden_dim)
        self.to_out = SkipMLP(d_model=hidden_dim)

        if self.use_route_condition:
            self.route_encoder = RouteEncoder(
                hidden_dim=hidden_dim,
                route_input_dim=route_input_dim,
                route_embed_size=route_embed_size,
                route_enc_size=hidden_dim,
                route_lstm_layers=route_lstm_layers,
            )
            self.route_fuse = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(inplace=True),
            )

        self.apply(weight_init)

    def _encode_route_condition(
        self,
        data: HeteroData,
        eval_mask: torch.Tensor,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        if not self.use_route_condition:
            return None
        if not has_route_data(data):
            return None
        focal_indices = find_focal_agent_indices(data['agent'])
        route_points = get_route_field_for_agent_eval_mask(
            data, 'route_points', eval_mask, focal_indices=focal_indices, device=device,
        )
        if route_points is None:
            return None
        route_mask = get_route_field_for_agent_eval_mask(
            data, 'route_mask', eval_mask, focal_indices=focal_indices, device=device,
        )
        route_emb = self.route_encoder(route_points, route_mask)
        has_route = get_route_field_for_agent_eval_mask(
            data, 'has_route', eval_mask, focal_indices=focal_indices, device=device,
        )
        if has_route is not None:
            route_emb = route_emb * has_route.to(device=device, dtype=route_emb.dtype).unsqueeze(-1)
        return route_emb

    def forward(self,
                m,
                beta,
                data: HeteroData,
                scene_enc: Mapping[str, torch.Tensor],
                num_samples: int,
                mm,
                mmscore,
                eval_mask,) -> Dict[str, torch.Tensor]:
        self.num_samples = num_samples
        pos_m = data['agent']['position'][eval_mask][:, self.num_historical_steps - 1, :self.input_dim]
        head_m = data['agent']['heading'][eval_mask][:, self.num_historical_steps - 1]
        head_vector_m = torch.stack([head_m.cos(), head_m.sin()], dim=-1)

        # scene_enc['x_a'] [num_agents, his_steps, 128]
        # x_t [num_agents x his_steps, 128]
        x_t = scene_enc['x_a'][eval_mask].reshape(-1, self.hidden_dim)

        # scene_enc['x_pl'] [num_pls, his_steps, 128]
        # x_pl [num_pls x num_samples, 128] take the encoding for the current time step
        x_pl = scene_enc['x_pl'][:, self.num_historical_steps - 1].repeat(self.num_samples, 1)

        # x_a [num_agents x num_samples, 128]
        x_a = scene_enc['x_a'][eval_mask][:, -1]
        route_emb = self._encode_route_condition(data, eval_mask, x_a.device)
        if route_emb is not None:
            x_a = self.route_fuse(torch.cat([x_a, route_emb], dim=-1))
        x_a = x_a.repeat(self.num_samples, 1)

        # mask_src [num_agents, his_steps]
        mask_src = data['agent']['valid_mask'][eval_mask][:, :self.num_historical_steps].contiguous()
        # only counts for the recent 20 steps
        mask_src[:, :self.num_historical_steps - self.num_t2m_steps] = False

        # test whether there exists last position at 110.
        # mask_dst [num_agents, num_samples]
        mask_dst = data['agent']['predict_mask'][eval_mask].any(dim=-1, keepdim=True).repeat(1, self.num_samples)

        pos_t = data['agent']['position'][eval_mask][:, :self.num_historical_steps, :self.input_dim].reshape(-1, self.input_dim)
        head_t = data['agent']['heading'][eval_mask][:, :self.num_historical_steps].reshape(-1)
        edge_index_t2m = bipartite_dense_to_sparse(mask_src.unsqueeze(2) & mask_dst[:, -1:].unsqueeze(1))
        rel_pos_t2m = pos_t[edge_index_t2m[0]] - pos_m[edge_index_t2m[1]]
        rel_head_t2m = wrap_angle(head_t[edge_index_t2m[0]] - head_m[edge_index_t2m[1]])
        r_t2m = torch.stack(
            [torch.norm(rel_pos_t2m[:, :2], p=2, dim=-1),
             angle_between_2d_vectors(ctr_vector=head_vector_m[edge_index_t2m[1]], nbr_vector=rel_pos_t2m[:, :2]),
             rel_head_t2m,
             (edge_index_t2m[0] % self.num_historical_steps) - self.num_historical_steps + 1], dim=-1)
        r_t2m = self.r_t2m_emb(continuous_inputs=r_t2m, categorical_embs=None)
        edge_index_t2m = bipartite_dense_to_sparse(mask_src.unsqueeze(2) & mask_dst.unsqueeze(1))
        r_t2m = r_t2m.repeat_interleave(repeats=self.num_samples, dim=0)

        pos_pl = data['map_polygon']['position'][:, :self.input_dim]
        orient_pl = data['map_polygon']['orientation']
        edge_index_pl2m = radius(
            x=pos_m[:, :2],
            y=pos_pl[:, :2],
            r=self.pl2m_radius,
            batch_x=data['agent']['batch'][eval_mask] if isinstance(data, Batch) else None,
            batch_y=data['map_polygon']['batch'] if isinstance(data, Batch) else None,
            max_num_neighbors=300)
        edge_index_pl2m = edge_index_pl2m[:, mask_dst[edge_index_pl2m[1], 0]]
        rel_pos_pl2m = pos_pl[edge_index_pl2m[0]] - pos_m[edge_index_pl2m[1]]
        rel_orient_pl2m = wrap_angle(orient_pl[edge_index_pl2m[0]] - head_m[edge_index_pl2m[1]])
        r_pl2m = torch.stack(
            [torch.norm(rel_pos_pl2m[:, :2], p=2, dim=-1),
             angle_between_2d_vectors(ctr_vector=head_vector_m[edge_index_pl2m[1]], nbr_vector=rel_pos_pl2m[:, :2]),
             rel_orient_pl2m], dim=-1)
        r_pl2m = self.r_pl2m_emb(continuous_inputs=r_pl2m, categorical_embs=None)
        edge_index_pl2m = torch.cat([edge_index_pl2m + i * edge_index_pl2m.new_tensor(
            [[data['map_polygon']['num_nodes']], [pos_m.size(0)]]) for i in range(self.num_samples)], dim=1)
        r_pl2m = r_pl2m.repeat(self.num_samples, 1)

        edge_index_a2m = radius_graph(
            x=pos_m[:, :2],
            r=self.a2m_radius,
            batch=data['agent']['batch'][eval_mask] if isinstance(data, Batch) else None,
            loop=False,
            max_num_neighbors=300)
        edge_index_a2m = edge_index_a2m[:, mask_src[:, -1][edge_index_a2m[0]] & mask_dst[edge_index_a2m[1], 0]]
        rel_pos_a2m = pos_m[edge_index_a2m[0]] - pos_m[edge_index_a2m[1]]
        rel_head_a2m = wrap_angle(head_m[edge_index_a2m[0]] - head_m[edge_index_a2m[1]])
        r_a2m = torch.stack(
            [torch.norm(rel_pos_a2m[:, :2], p=2, dim=-1),
             angle_between_2d_vectors(ctr_vector=head_vector_m[edge_index_a2m[1]], nbr_vector=rel_pos_a2m[:, :2]),
             rel_head_a2m], dim=-1)
        r_a2m = self.r_a2m_emb(continuous_inputs=r_a2m, categorical_embs=None)
        edge_index_a2m = torch.cat(
            [edge_index_a2m + i * edge_index_a2m.new_tensor([pos_m.size(0)]) for i in
             range(self.num_samples)], dim=1)
        r_a2m = r_a2m.repeat(self.num_samples, 1)

        if self.use_joint_denoising:
            # Original Full RAPID: m_i can receive the current noisy-future
            # feature of neighboring agent j through radius-graph edges.
            edge_index_m2m = edge_index_a2m
            r_m2m = r_a2m
        else:
            # Independent ablation: graph-diagonal/self-edge-only m2m.  Map,
            # observed-history agent context (a2m), own history (t2m), route,
            # prior, and all diffusion operations remain untouched.
            valid_self = mask_src[:, -1] & mask_dst[:, 0]
            self_idx = torch.nonzero(valid_self, as_tuple=False).squeeze(-1)
            edge_index_m2m_base = torch.stack([self_idx, self_idx], dim=0)
            r_m2m_base = self.r_a2m_emb(
                continuous_inputs=pos_m.new_zeros((self_idx.numel(), 3)),
                categorical_embs=None,
            )
            edge_index_m2m = torch.cat(
                [edge_index_m2m_base + i * edge_index_m2m_base.new_tensor([pos_m.size(0)])
                 for i in range(self.num_samples)],
                dim=1,
            )
            r_m2m = r_m2m_base.repeat(self.num_samples, 1)
            if edge_index_m2m.numel() > 0:
                src_agent = edge_index_m2m[0] % pos_m.size(0)
                dst_agent = edge_index_m2m[1] % pos_m.size(0)
                if not torch.equal(src_agent, dst_agent):
                    raise AssertionError('independent m2m graph contains a cross-agent edge')

        beta_emb = self.noise_emb(beta)


        # print(m.size())
        m = self.proj_in(m)
        m = m.reshape(-1, self.hidden_dim)
        if route_emb is not None:
            m = m + route_emb.repeat_interleave(self.num_samples, dim=0)
        m_sum = m
        for i in range(self.num_layers):
            m = m + beta_emb
            m = self.t2m_propose_attn_layers[i]((x_t, m), r_t2m, edge_index_t2m)
            # [num_samples, num_agents, dim]
            m = m.reshape(-1, self.num_samples, self.hidden_dim).transpose(0, 1).reshape(-1, self.hidden_dim)
            m = self.pl2m_propose_attn_layers[i]((x_pl, m), r_pl2m, edge_index_pl2m)
            m = self.a2m_propose_attn_layers[i]((x_a, m), r_a2m, edge_index_a2m)
            m = self.m2m_propose_attn_layer[i]((m, m), r_m2m, edge_index_m2m)
            m = m.reshape(self.num_samples, -1, self.hidden_dim).transpose(0, 1).reshape(-1, self.hidden_dim)

            # m = self.ms2m_propose_attn_layer[i]((flat_ms_emb, m), None, edge_index_ms2m)
            m_sum += m

        # out1 = self.linear1(torch.cat([m,x_a,beta_emb],dim=-1))
        # out1 = self.mlp1(out1)

        # out2 = m + out1
        # out2 = self.linear2(torch.cat([out2,x_a,beta_emb],dim=-1))
        # out2 = self.mlp2(out2)

        # out = m + self.to_out(m+out1+out2)

        # out = m_sum


        out = self.to_out(m_sum)

        # out = self.to_out(m_sum)
        out = out.reshape(-1, self.num_samples, self.hidden_dim)

        return self.proj_out(out)

class MyMLP(torch.nn.Module):
    def __init__(self, d_in = 128, d_h = 128, d_out = 128, act_layer=nn.GELU, drop=0.):
        super().__init__()
        self.linear_in = torch.nn.Linear(d_in, d_h)
        self.ac = act_layer()
        self.linear_out = torch.nn.Linear(d_h, d_out)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        out = self.linear_in(x)
        out = self.ac(out)
        out = self.drop(out)
        out = self.linear_out(out)
        return out

class VarianceSchedule(nn.Module):

    def __init__(self, num_steps, mode='linear',beta_1=1e-4, beta_T=5e-2,cosine_s=8e-3):
        super().__init__()
        assert mode in ('linear', 'cosine')
        self.num_steps = num_steps
        self.beta_1 = beta_1
        self.beta_T = beta_T
        self.mode = mode

        if mode == 'linear':
            betas = torch.linspace(beta_1, beta_T, steps=num_steps)
        elif mode == 'cosine':
            timesteps = (
            torch.arange(num_steps + 1) / num_steps + cosine_s
            )
            alphas = timesteps / (1 + cosine_s) * math.pi / 2
            alphas = torch.cos(alphas).pow(2)
            alphas = alphas / alphas[0]
            betas = 1 - alphas[1:] / alphas[:-1]
            betas = betas.clamp(max=0.999)

        betas = torch.cat([torch.zeros([1]), betas], dim=0)     # Padding

        alphas = 1 - betas

        log_alphas = torch.log(alphas)
        for i in range(1, log_alphas.size(0)):  # 1 to T
            log_alphas[i] += log_alphas[i - 1]
        alpha_bars = log_alphas.exp()
        # print('alpha_bars',alpha_bars)
        # print('beta / sqrt 1 - alpha_bars',betas/torch.sqrt(1-alpha_bars))
        # print('1/ sqrt 1 - alpha_bars',1/torch.sqrt(1-alpha_bars))
        # print(' 1 - alpha_bars',(1-alpha_bars[:-1])/(1-alpha_bars[1:]))
        # exit()
        sigmas_flex = torch.sqrt(betas)
        sigmas_inflex = torch.zeros_like(sigmas_flex)
        for i in range(1, sigmas_flex.size(0)):
            sigmas_inflex[i] = ((1 - alpha_bars[i-1]) / (1 - alpha_bars[i])) * betas[i]
        sigmas_inflex = torch.sqrt(sigmas_inflex)

        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alpha_bars', alpha_bars)
        self.register_buffer('sigmas_flex', sigmas_flex)
        self.register_buffer('sigmas_inflex', sigmas_inflex)

        # kt
        sqrt_alpha_bars = torch.sqrt(alpha_bars)
        # kt = sqrt_alpha_bars * (1 - sqrt_alpha_bars) # quadratic-shift
        # kt = torch.linspace(0, 0, steps=num_steps+1)
        kt = 1 - sqrt_alpha_bars # shifted diffusion
        # print('kt', kt)
        # exit()
        # kt[0] = 0
        self.register_buffer('kt', kt)

        inv_sqrt_alpha = 1 / torch.sqrt(alphas)
        co_g = betas / torch.sqrt(1-alpha_bars)
        co_st = torch.sqrt(alphas[1:]) * (1-alpha_bars[:-1])/(1-alpha_bars[1:])
        co_st = torch.cat([torch.tensor([0]),co_st])
        co_z = torch.sqrt((1-alpha_bars[:-1])/(1-alpha_bars[1:])*betas[1:])
        co_z = torch.cat([torch.tensor([0]),co_z])
        self.register_buffer('inv_sqrt_alpha', inv_sqrt_alpha)
        self.register_buffer('co_g', co_g)
        self.register_buffer('co_st', co_st)
        self.register_buffer('co_z', co_z)


    def uniform_sample_t(self, batch_size):
        ts = np.random.choice(np.arange(1, self.num_steps+1), batch_size)
        return ts.tolist()

    def get_sigmas(self, t, flexibility):
        assert 0 <= flexibility and flexibility <= 1
        sigmas = self.sigmas_flex[t] * flexibility + self.sigmas_inflex[t] * (1 - flexibility)
        return sigmas

class SkipMLP(torch.nn.Module):
    def __init__(self, d_model = 128, act_layer=nn.GELU):
        super().__init__()
        self.linear = torch.nn.Linear(d_model, d_model)
        self.ac = act_layer()
        self.norm1 = nn.LayerNorm([d_model])
        self.norm2 = nn.LayerNorm([d_model])

    def forward(self, x):
        out = x + self.ac(self.linear(x))
        out = self.norm2(x + self.norm1(out))
        return out
