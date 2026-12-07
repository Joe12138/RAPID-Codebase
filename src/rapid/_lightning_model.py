"""RAPID model bound to the bundled Frenet runtime."""

from ._prototype_prior import RoutePrototypePriorMixin
from ._runtime.predictors.diffnet_frenet import DiffNetFrenet


class DiffNetFrenetMultiRoutePrototype(RoutePrototypePriorMixin, DiffNetFrenet):
    """Joint Frenet diffusion with adaptive longitudinal and lateral priors."""
