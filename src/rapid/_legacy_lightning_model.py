"""Concrete RAPID model, imported after selecting the compatible backend."""

import torch
from modules.joint_diffusion_frenet import JointDiffusionFrenet
from predictors.diffnet_frenet import DiffNetFrenet

from ._prototype_prior import RoutePrototypePriorMixin
from .sampling import sample_opd


class RAPIDJointDiffusion(JointDiffusionFrenet):
    """Use RAPID's sampler with the backend's denoiser and loss."""

    sample_opd = sample_opd


class DiffNetFrenetMultiRoutePrototype(RoutePrototypePriorMixin, DiffNetFrenet):
    """Joint Frenet diffusion with RAPID's adaptive route prototypes."""

    def __init__(self, args, **kwargs):
        super().__init__(args, **kwargs)
        # Preserve the backbone's initial parameter values and random stream.
        with torch.random.fork_rng(devices=[]):
            sampler = RAPIDJointDiffusion(args)
        sampler.load_state_dict(self.joint_diffusion.state_dict())
        self.joint_diffusion = sampler
