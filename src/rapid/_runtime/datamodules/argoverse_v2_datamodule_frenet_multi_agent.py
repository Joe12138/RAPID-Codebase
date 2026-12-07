# Adapted for the bundled RAPID runtime. See the README for upstream attribution.
# Copyright (c) 2023, Zikang Zhou. All rights reserved.
"""Lightning datamodule for multi-agent Frenet route training.

Uses per-agent baked routes from ``datasets/argoverse_v2_dataset_frenet_multi_agent.py``
(``argo2_route_search_multi_agent.py`` output). Each scenario pkl may contain multiple
route-bearing agents; ``find_focal_agent_indices`` selects all of them for joint training.
"""
from __future__ import annotations

import os
import pickle
from typing import Callable, Optional

import pytorch_lightning as pl
from torch_geometric.loader import DataLoader

from rapid._runtime.datasets.argoverse_v2_dataset_frenet_multi_agent import (
    ArgoverseV2DatasetFrenet as ArgoverseV2DatasetFrenetMultiAgent,
)
from rapid._runtime.transforms.target_builder import TargetBuilder


def is_multi_agent_baked_processed_dir(processed_dir: Optional[str]) -> bool:
    """True when processed pkls store per-agent routes on ``data['agent']``."""
    if not processed_dir:
        return False
    processed_dir = os.path.expanduser(os.path.normpath(processed_dir))
    if not os.path.isdir(processed_dir):
        return False
    pkls = sorted(
        name
        for name in os.listdir(processed_dir)
        if name.endswith(('pkl', 'pickle')) and os.path.isfile(os.path.join(processed_dir, name))
    )
    if not pkls:
        return False
    with open(os.path.join(processed_dir, pkls[0]), 'rb') as handle:
        raw = pickle.load(handle)
    agent = raw.get('agent')
    if not isinstance(agent, dict):
        return False
    has_route = agent.get('has_route')
    if has_route is None:
        return False
    route_node = raw.get('route')
    if isinstance(route_node, dict) and 'route_points' in route_node:
        return False
    return True


class ArgoverseV2DataModuleFrenetMultiAgent(pl.LightningDataModule):

    def __init__(
        self,
        root: str,
        train_batch_size: int,
        val_batch_size: int,
        test_batch_size: int,
        shuffle: bool = True,
        num_workers: int = 0,
        pin_memory: bool = True,
        persistent_workers: bool = True,
        train_raw_dir: Optional[str] = None,
        val_raw_dir: Optional[str] = None,
        test_raw_dir: Optional[str] = None,
        train_processed_dir: Optional[str] = None,
        val_processed_dir: Optional[str] = None,
        test_processed_dir: Optional[str] = None,
        train_transform: Optional[Callable] = None,
        val_transform: Optional[Callable] = None,
        test_transform: Optional[Callable] = None,
        use_frenet_target: bool = False,
        use_route_condition: bool = False,
        route_samples_pkl: Optional[str] = None,
        train_route_samples_pkl: Optional[str] = None,
        val_route_samples_pkl: Optional[str] = None,
        num_route_points: int = 48,
        route_horizon_m: float = 170.0,
        dense_route_step_m: float = 1.0,
        dense_route_horizon_m: float = 170.0,
        max_dense_route_points: int = 192,
        filter_long_future_progress: bool = True,
        max_future_progress_m: float = 170.0,
        pca_s_mean_path: Optional[str] = None,
        pca_VT_k_path: Optional[str] = None,
        **kwargs,
    ) -> None:
        super().__init__()
        self.root = root
        self.train_batch_size = train_batch_size
        self.val_batch_size = val_batch_size
        self.test_batch_size = test_batch_size
        self.shuffle = shuffle
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.persistent_workers = persistent_workers and num_workers > 0
        self.train_raw_dir = train_raw_dir
        self.val_raw_dir = val_raw_dir
        self.test_raw_dir = test_raw_dir
        self.train_processed_dir = train_processed_dir
        self.val_processed_dir = val_processed_dir
        self.test_processed_dir = test_processed_dir
        self.use_frenet_target = bool(use_frenet_target)
        self.use_route_condition = bool(use_route_condition)

        def _optional_path(value: Optional[str]) -> Optional[str]:
            if value is None:
                return None
            value = str(value).strip()
            return value if value else None

        train_pkl = _optional_path(train_route_samples_pkl)
        val_pkl = _optional_path(val_route_samples_pkl)
        shared_pkl = _optional_path(route_samples_pkl)
        self.train_route_samples_pkl = train_pkl if train_pkl is not None else shared_pkl
        self.val_route_samples_pkl = val_pkl if val_pkl is not None else shared_pkl
        self.num_route_points = int(num_route_points)
        self.route_horizon_m = float(route_horizon_m)
        self.dense_route_step_m = float(dense_route_step_m)
        self.dense_route_horizon_m = float(dense_route_horizon_m)
        self.max_dense_route_points = int(max_dense_route_points)
        self.filter_long_future_progress = bool(filter_long_future_progress)
        self.max_future_progress_m = float(max_future_progress_m)
        self.pca_s_mean_path = pca_s_mean_path
        self.pca_VT_k_path = pca_VT_k_path
        self.num_historical_steps = int(kwargs.get('num_historical_steps', 50))
        self.num_future_steps = int(kwargs.get('num_future_steps', 60))
        self.train_transform = train_transform or TargetBuilder(
            self.num_historical_steps, self.num_future_steps,
        )
        self.val_transform = val_transform or TargetBuilder(
            self.num_historical_steps, self.num_future_steps,
        )
        self.test_transform = test_transform

    def _build_dataset(self, split: str):
        route_pkl = self.train_route_samples_pkl if split == 'train' else self.val_route_samples_pkl
        raw_dir = self.train_raw_dir if split == 'train' else self.val_raw_dir
        processed_dir = self.train_processed_dir if split == 'train' else self.val_processed_dir
        transform = self.train_transform if split == 'train' else self.val_transform
        if processed_dir and os.path.isdir(processed_dir):
            has_pkls = any(
                name.endswith(('pkl', 'pickle'))
                and os.path.isfile(os.path.join(processed_dir, name))
                for name in os.listdir(processed_dir)
            )
            if has_pkls and not is_multi_agent_baked_processed_dir(processed_dir):
                raise ValueError(
                    f"processed_dir for split={split!r} does not look like multi-agent Frenet pkls "
                    f"(expected per-agent has_route, no graph-level route node): {processed_dir}. "
                    "Use a multi-agent baked split, or provide raw AV2 scenarios and a route-samples pickle."
                )
        return ArgoverseV2DatasetFrenetMultiAgent(
            root=self.root,
            split=split,
            frenet_sample_pkl_path=route_pkl,
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            transform=transform,
            num_historical_steps=self.num_historical_steps,
            num_future_steps=self.num_future_steps,
            num_route_points=self.num_route_points,
            route_horizon_m=self.route_horizon_m,
            dense_route_step_m=self.dense_route_step_m,
            dense_route_horizon_m=self.dense_route_horizon_m,
            max_dense_route_points=self.max_dense_route_points,
            pca_s_mean_path=self.pca_s_mean_path,
            pca_VT_k_path=self.pca_VT_k_path,
            filter_invalid_route=True,
            require_frenet_target=self.use_frenet_target,
            route_filter_verbose=(split == 'train'),
        )

    def prepare_data(self) -> None:
        return

    def setup(self, stage: Optional[str] = None) -> None:
        self.train_dataset = self._build_dataset('train')
        self.val_dataset = self._build_dataset('val')

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.train_batch_size,
            shuffle=self.shuffle,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.val_batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
        )
