"""Load and sample from a RAPID model using baked route-conditioned scenes."""

from __future__ import annotations

from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path

import torch

from .assets import bind_frenet_assets
from .backend import model_class


@dataclass(frozen=True)
class FutureSamples:
    """Joint futures in the local and world frames, both [agents, samples, steps, 2]."""

    local_xy: torch.Tensor
    world_xy: torch.Tensor
    agent_indices: torch.Tensor


def load_checkpoint(
    checkpoint: str | Path,
    *,
    backend_root: str | Path | None = None,
    qcnet_checkpoint: str | Path,
    pca_dir: str | Path,
    device: str | torch.device = "cpu",
):
    """Load a trusted Lightning checkpoint with local QCNet and Frenet assets."""
    model_type = model_class(backend_root)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    hparams = payload.get("hyper_parameters", {})
    saved = hparams.get("args")
    if not isinstance(saved, (Namespace, dict)):
        raise ValueError("expected a RAPID Lightning checkpoint with hyper_parameters.args")
    args = Namespace(**(vars(saved) if isinstance(saved, Namespace) else saved))
    if getattr(args, "prior_type", None) != "route" or not getattr(args, "route_prior_multi_prototype", False):
        raise ValueError("expected a checkpoint trained with the multi-prototype route prior")
    args.qcnet_ckpt_path = str(Path(qcnet_checkpoint).expanduser().resolve())
    if not Path(args.qcnet_ckpt_path).is_file():
        raise FileNotFoundError(args.qcnet_ckpt_path)
    bind_frenet_assets(args, pca_dir)
    model = model_type(args)
    model.add_extra_param(args)
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.to(device).eval()


def load_baked_scene(path: str | Path, *, history_steps: int = 50, future_steps: int = 60):
    """Load a trusted AV2 graph pickle and build a single-scene PyG batch."""
    import pickle

    from torch_geometric.data import Batch, HeteroData

    from ._runtime.transforms.target_builder import TargetBuilder

    with Path(path).expanduser().open("rb") as handle:
        graph = pickle.load(handle)
    if isinstance(graph, dict):
        graph = HeteroData(graph)
    if not isinstance(graph, HeteroData):
        raise TypeError("expected a baked AV2 graph dictionary or HeteroData")
    if isinstance(graph, Batch):
        raise ValueError("load_baked_scene expects one unbatched scene")
    transform = TargetBuilder(history_steps, future_steps)
    return Batch.from_data_list([transform(graph)])


def _local_to_world(local: torch.Tensor, origin: torch.Tensor, heading: torch.Tensor) -> torch.Tensor:
    if local.ndim != 4 or local.shape[0] != origin.shape[0] or local.shape[-1] != 2:
        raise ValueError(f"expected decoded futures [agents, samples, steps, 2], got {tuple(local.shape)}")
    cos, sin = heading.cos(), heading.sin()
    inverse = torch.stack([cos, sin, -sin, cos], dim=-1).reshape(-1, 1, 2, 2)
    return local @ inverse + origin[:, None, None, :2]


@torch.inference_mode()
def sample_futures(model, scene, *, num_samples: int | None = None) -> FutureSamples:
    """Generate joint trajectories for valid agents in a baked PyG HeteroData batch."""
    from .route_batch import get_marginal_route_tensors

    model.eval()
    data = scene.clone().to(model.device)
    batch = model._prepare_frenet_diffusion_batch(data)
    if batch is None or not bool(batch["eval_mask_focal"].any()):
        raise ValueError("scene has no eligible agents with valid baked Frenet routes")
    count = model.num_eval_samples if num_samples is None else num_samples
    if count < 1:
        raise ValueError("num_samples must be positive")
    focal_indices = batch["focal_indices"]
    focal_mask = batch["eval_mask_focal"]
    sample_mean, sample_std, _, _ = model.resolve_opd_mean_std(batch, count)
    modes = model.joint_diffusion.sample(
        count,
        data=data,
        scene_enc=batch["scene_enc"],
        mean=sample_mean,
        std=sample_std,
        mm=batch["marginal_mode"],
        mmscore=batch["mmscore"],
        sampling=model.sampling,
        stride=model.sampling_stride,
        eval_mask=batch["focal_eval_mask"],
    )
    if model.cond_norm:
        has_profiles = batch.get("route_profile_means") is not None
        normalization_mean = sample_mean if has_profiles else batch["marg_mean"]
        normalization_std = sample_std if has_profiles else batch["marg_std"]
        modes = model.unnormalize(modes, normalization_mean, normalization_std)

    _, _, _, points, arc_length, mask, _, s0, _ = get_marginal_route_tensors(
        data, focal_indices, focal_mask, prefer_dense=True, device=model.device,
    )
    local = model.joint_diffusion.frenet_lat2xy(
        modes, model.V_k, model.s_mean, model.latent_mean, model.latent_std,
        history_s0=s0, route_points=points, route_s=arc_length, route_mask=mask,
        unnormalize_fn=model.unnormalize, num_future_steps=model.num_future_steps,
    )
    indices = focal_indices[focal_mask]
    last_history = model.num_historical_steps - 1
    origin = batch["agent"]["position"][indices, last_history]
    heading = batch["agent"]["heading"][indices, last_history]
    return FutureSamples(local, _local_to_world(local, origin, heading), indices)
