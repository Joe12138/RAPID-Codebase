"""Bind RAPID's route-prior implementation to a compatible Frenet runtime."""

from __future__ import annotations

from importlib import import_module
import os
from pathlib import Path
import sys


def _backend_module(name: str, location: str | Path):
    root = Path(location).expanduser().resolve()
    expected = root.joinpath(*name.split(".")).with_suffix(".py")
    if not expected.is_file():
        raise ValueError(f"the Frenet backend at {root} is missing {expected.relative_to(root)}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    module = import_module(name)
    if Path(module.__file__).resolve() != expected.resolve():
        raise ImportError(f"{name} is already loaded from a different checkout. Use a fresh process.")
    return module


def model_class(backend_root: str | Path | None = None):
    """Resolve the bundled RAPID model or an explicit legacy Frenet checkout."""
    location = backend_root or os.environ.get("RAPID_BACKEND_ROOT")
    if location:
        _backend_module("predictors.diffnet_frenet", location)
        from ._legacy_lightning_model import DiffNetFrenetMultiRoutePrototype
    else:
        from ._lightning_model import DiffNetFrenetMultiRoutePrototype
    return DiffNetFrenetMultiRoutePrototype


def datamodule_class(backend_root: str | Path | None = None):
    """Resolve the AV2 Frenet datamodule for the selected runtime."""
    location = backend_root or os.environ.get("RAPID_BACKEND_ROOT")
    name = "datamodules.argoverse_v2_datamodule_frenet_multi_agent"
    module = _backend_module(name, location) if location else import_module(f"rapid._runtime.{name}")
    return module.ArgoverseV2DataModuleFrenetMultiAgent
