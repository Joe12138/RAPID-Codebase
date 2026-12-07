"""Bind compatible Frenet projection and normalization arrays to model arguments."""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path


def bind_frenet_assets(args: Namespace, pca_dir: str | Path) -> None:
    """Populate the model and data loader paths using the saved basis dimension."""
    root = Path(pca_dir).expanduser().resolve()
    dim = args.frenet_latent_dim
    asset_paths = {
        "path_pca_s_mean": root / f"s_mean_{dim}.npy",
        "path_pca_VT_k": root / f"VT_k_{dim}.npy",
        "path_pca_V_k": root / f"V_k_{dim}.npy",
        "path_pca_latent_mean": root / f"latent_mean_{dim}.npy",
        "path_pca_latent_std": root / f"latent_std_{dim}.npy",
    }
    missing = [str(path) for path in asset_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing Frenet assets: " + ", ".join(missing))
    for name, path in asset_paths.items():
        setattr(args, name, str(path))
    args.pca_s_mean_path = args.path_pca_s_mean
    args.pca_VT_k_path = args.path_pca_VT_k
    args.m_dim = dim
