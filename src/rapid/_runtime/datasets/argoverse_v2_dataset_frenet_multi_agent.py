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
import json
import math
import os
import pickle
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Dataset
from torch_geometric.data import HeteroData
from tqdm import tqdm


from rapid._runtime.utils import safe_list_index
from rapid._runtime.utils import side_to_directed_lineseg
from rapid.route_batch import prepare_route_node_storage
from rapid.route_batch import build_valid_route_sample_indices
from rapid.route_batch import sample_has_valid_route

try:
    from av2.geometry.interpolate import compute_midpoint_line
    from av2.map.map_api import ArgoverseStaticMap
    from av2.map.map_primitives import Polyline
    from av2.utils.io import read_json_file
except ImportError:
    compute_midpoint_line = object
    ArgoverseStaticMap = object
    Polyline = object
    read_json_file = object


ROUTE_INTENT_TO_ID = {
    "unknown": 0,
    "straight": 1,
    "left_turn": 2,
    "right_turn": 3,
    "u_turn": 4,
}

FRENET_VALID_ROUTE_INDEX_CACHE = "frenet_valid_route_index.json"


def cumulative_arc_length(polyline_xy: np.ndarray) -> np.ndarray:
    polyline_xy = np.asarray(polyline_xy, dtype=np.float64)
    if polyline_xy.shape[0] <= 1:
        return np.zeros(polyline_xy.shape[0], dtype=np.float64)
    seg_lens = np.linalg.norm(np.diff(polyline_xy, axis=0), axis=1)
    cum = np.zeros(polyline_xy.shape[0], dtype=np.float64)
    cum[1:] = np.cumsum(seg_lens)
    return cum


def polyline_length(polyline_xy: np.ndarray) -> float:
    cum_s = cumulative_arc_length(polyline_xy)
    return float(cum_s[-1]) if cum_s.size else 0.0


def interpolate_polyline_by_s(polyline_xy: np.ndarray, cum_s: np.ndarray, s_val: float) -> np.ndarray:
    if polyline_xy.shape[0] == 0:
        return np.zeros(2, dtype=np.float64)
    if polyline_xy.shape[0] == 1:
        return polyline_xy[0].copy()
    route_length = float(cum_s[-1])
    s_val = float(np.clip(s_val, 0.0, route_length))
    seg_idx = int(np.clip(int(np.searchsorted(cum_s, s_val, side="right") - 1), 0, polyline_xy.shape[0] - 2))
    a, b = polyline_xy[seg_idx], polyline_xy[seg_idx + 1]
    seg_len = float(cum_s[seg_idx + 1] - cum_s[seg_idx])
    if seg_len < 1e-6:
        return a.copy()
    return a + ((s_val - cum_s[seg_idx]) / seg_len) * (b - a)


def sample_route_from_s(
    route_centerline: np.ndarray,
    s0: float,
    horizon_m: float,
    num_points: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    route_centerline = np.asarray(route_centerline, dtype=np.float64)
    num_points = int(num_points)
    if route_centerline.ndim != 2 or route_centerline.shape[0] < 2 or num_points <= 0:
        empty = max(num_points, 0)
        return (
            np.zeros((empty, 2), dtype=np.float64),
            np.zeros(empty, dtype=bool),
            np.zeros(empty, dtype=np.float64),
        )
    cum_s = cumulative_arc_length(route_centerline)
    route_length = float(cum_s[-1])
    s_values = np.linspace(float(s0), float(s0) + float(horizon_m), num_points, dtype=np.float64)
    route_mask = s_values <= route_length + 1e-6
    s_clipped = np.clip(s_values, 0.0, route_length)
    route_points = np.stack(
        [interpolate_polyline_by_s(route_centerline, cum_s, s) for s in s_clipped], axis=0,
    )
    return route_points, route_mask, s_clipped


def sample_dense_route_from_s(
    route_centerline: np.ndarray,
    s0: float,
    horizon_m: float = 170.0,
    step_m: float = 1.0,
    max_points: int = 192,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    route_centerline = np.asarray(route_centerline, dtype=np.float64)
    max_points = int(max_points)
    if route_centerline.ndim != 2 or route_centerline.shape[0] < 2 or max_points <= 0:
        return (
            np.zeros((max(max_points, 0), 2), dtype=np.float64),
            np.zeros(max_points, dtype=np.float64),
            np.zeros(max_points, dtype=bool),
        )
    cum_s = cumulative_arc_length(route_centerline)
    route_length = float(cum_s[-1])
    s_values = np.arange(float(s0), float(s0) + float(horizon_m) + 1e-6, float(step_m), dtype=np.float64)
    if s_values.size == 0:
        s_values = np.asarray([float(s0)], dtype=np.float64)
    route_mask = s_values <= route_length + 1e-6
    s_clipped = np.clip(s_values, 0.0, route_length)
    route_points = np.stack(
        [interpolate_polyline_by_s(route_centerline, cum_s, s) for s in s_clipped], axis=0,
    )
    if route_points.shape[0] > max_points:
        route_points = route_points[:max_points]
        route_mask = route_mask[:max_points]
        s_clipped = s_clipped[:max_points]
    num_valid = int(route_points.shape[0])
    padded_points = np.zeros((max_points, 2), dtype=np.float64)
    padded_s = np.full(max_points, route_length, dtype=np.float64)
    padded_mask = np.zeros(max_points, dtype=bool)
    if num_valid > 0:
        padded_points[:num_valid] = route_points
        padded_s[:num_valid] = s_clipped
        padded_mask[:num_valid] = route_mask
        if num_valid < max_points:
            padded_points[num_valid:] = route_points[num_valid - 1]
    return padded_points, padded_s, padded_mask


def transform_points_to_agent_frame(
    points_xy: np.ndarray,
    origin_xy: np.ndarray,
    heading: float,
) -> np.ndarray:
    points_xy = np.asarray(points_xy, dtype=np.float64)
    origin_xy = np.asarray(origin_xy, dtype=np.float64).reshape(2)
    delta = points_xy - origin_xy.reshape(1, 2)
    cos_h = math.cos(-float(heading))
    sin_h = math.sin(-float(heading))
    x_local = delta[:, 0] * cos_h - delta[:, 1] * sin_h
    y_local = delta[:, 0] * sin_h + delta[:, 1] * cos_h
    return np.stack([x_local, y_local], axis=-1)


def compute_future_progress_m(sample: Dict[str, Any], num_history_steps: int) -> Optional[float]:
    projection = sample.get("projection", {})
    s_full = projection.get("s_m")
    if s_full is None:
        return None
    s_full = np.asarray(s_full, dtype=np.float64).reshape(-1)
    hist_steps = int(sample.get("num_history_steps", num_history_steps))
    if hist_steps <= 0 or hist_steps > s_full.shape[0]:
        return None
    future_frenet = sample.get("future_frenet", {})
    if "x_frenet" in future_frenet:
        x_frenet = np.asarray(future_frenet["x_frenet"], dtype=np.float64).reshape(-1)
        if x_frenet.size % 2 != 0 or x_frenet.size == 0:
            return None
        return float(np.sum(x_frenet.reshape(-1, 2)[:, 0]))
    return None


class ArgoverseV2DatasetFrenet(Dataset):
    """Multi-agent Frenet route dataset for Argoverse 2 Motion Forecasting.

    Unlike the single-agent v3 dataset (one baked route per scenario stored in a
    graph-level ``route`` node, always the FOCAL_TRACK), this variant consumes the
    multi-agent route search output (``argo2_route_search_multi_agent.py``), where
    the flat sample list contains one entry per eligible (scenario_id, track_id)
    agent. ``process`` groups samples by scenario and writes **one pkl per scenario**
    (``{scenario_id}.pkl``) with the route/Frenet fields baked **per agent** onto the
    ``agent`` node (legacy per-agent route format), so all agents-to-predict in a
    scenario are predicted jointly in a single forward pass.

    Route-bearing agents have per-agent ``has_route``/``has_frenet_target`` set True;
    other agents keep zero defaults. The route-aware ``find_focal_agent_indices``
    (utils/frenet_route_batch.py) then selects every agent that has a baked route.

    See https://www.argoverse.org/av2.html for more information about the dataset.

    Args:
        root (string): the root folder of the dataset. If you've downloaded the raw .tar file, placing it in the root
            folder will skip downloading automatically.
        split (string): specify the split of the dataset: `"train"` | `"val"` | `"test"`.
        raw_dir (string, optional): optionally specify the directory of the raw data. By default, the raw directory is
            path/to/root/split/raw/. If specified, the path of the raw log is path/to/raw_dir/log_id. If all logs
            exist in the raw directory, file downloading/extraction will be skipped. (default: None)
        processed_dir (string, optional): optionally specify the directory of the processed data. By default, the
            processed directory is path/to/root/split/processed/. If specified, the path of the processed .pkl files is
            path/to/processed_dir/*.pkl. If all .pkl files exist in the processed directory, file downloading/extraction
            and data preprocessing will be skipped. (default: None)
        transform (callable, optional): a function/transform that takes in an :obj:`torch_geometric.data.Data` object
            and returns a transformed version. The data object will be transformed before every access. (default: None)
        dim (int, Optional): 2D or 3D data. (default: 3)
        num_historical_steps (int, Optional): the number of historical time steps. (default: 50)
        num_future_steps (int, Optional): the number of future time steps. (default: 60)
        predict_unseen_agents (boolean, Optional): if False, filter out agents that are unseen during the historical
            time steps. (default: False)
        vector_repr (boolean, Optional): if True, a time step t is valid only when both t and t-1 are valid.
            (default: True)
    """

    def __init__(self,
                 root: str,
                 split: str,
                 frenet_sample_pkl_path: Optional[str] = None,
                 raw_dir: Optional[str] = None,
                 processed_dir: Optional[str] = None,
                 transform: Optional[Callable] = None,
                 dim: int = 3,
                 num_historical_steps: int = 50,
                 num_future_steps: int = 60,
                 predict_unseen_agents: bool = False,
                 vector_repr: bool = True,
                 num_route_points: int = 48,
                 route_horizon_m: float = 170.0,
                 dense_route_step_m: float = 1.0,
                 dense_route_horizon_m: float = 170.0,
                 max_dense_route_points: int = 192,
                 pca_s_mean_path: Optional[str] = None,
                 pca_VT_k_path: Optional[str] = None,
                 filter_invalid_route: bool = True,
                 require_frenet_target: bool = False,
                 route_filter_verbose: bool = False) -> None:
        root = os.path.expanduser(os.path.normpath(root))
        if not os.path.isdir(root):
            os.makedirs(root)
        if split not in ('train', 'val', 'test'):
            raise ValueError(f'{split} is not a valid split')
        self.split = split

        self.frenet_sample_pkl_path = frenet_sample_pkl_path

        if raw_dir is None:
            raw_dir = os.path.join(root, split)
            self._raw_dir = raw_dir
            if os.path.isdir(self._raw_dir):
                self._raw_file_names = [name for name in os.listdir(self._raw_dir) if
                                        os.path.isdir(os.path.join(self._raw_dir, name))]
            else:
                self._raw_file_names = []
        else:
            raw_dir = os.path.expanduser(os.path.normpath(raw_dir))
            self._raw_dir = raw_dir
            if os.path.isdir(self._raw_dir):
                self._raw_file_names = [name for name in os.listdir(self._raw_dir) if
                                        os.path.isdir(os.path.join(self._raw_dir, name))]
            else:
                self._raw_file_names = []

        if processed_dir is None:
            processed_dir = os.path.join(root, f'OptTrajDiff_{split}_processed_{num_historical_steps}_{num_future_steps}_frenet')
            self._processed_dir = processed_dir
            if os.path.isdir(self._processed_dir):
                self._processed_file_names = [name for name in os.listdir(self._processed_dir) if
                                              os.path.isfile(os.path.join(self._processed_dir, name)) and
                                              name.endswith(('pkl', 'pickle'))]
            else:
                self._processed_file_names = []
        else:
            processed_dir = os.path.expanduser(os.path.normpath(processed_dir))
            self._processed_dir = processed_dir
            if os.path.isdir(self._processed_dir):
                self._processed_file_names = [name for name in os.listdir(self._processed_dir) if
                                              os.path.isfile(os.path.join(self._processed_dir, name)) and
                                              name.endswith(('pkl', 'pickle'))]
            else:
                self._processed_file_names = []

        self.dim = dim
        self.num_historical_steps = num_historical_steps
        self.num_future_steps = num_future_steps
        self.num_steps = num_historical_steps + num_future_steps
        self.predict_unseen_agents = predict_unseen_agents
        self.vector_repr = vector_repr
        self.num_route_points = int(num_route_points)
        self.route_horizon_m = float(route_horizon_m)
        self.dense_route_step_m = float(dense_route_step_m)
        self.dense_route_horizon_m = float(dense_route_horizon_m)
        self.max_dense_route_points = int(max_dense_route_points)
        self.filter_invalid_route = bool(filter_invalid_route)
        self.require_frenet_target = bool(require_frenet_target)
        self.route_filter_verbose = bool(route_filter_verbose)
        self._dataset_indices: Optional[List[int]] = None
        self.route_filter_stats: Dict[str, Any] = {}
        self._pca_s_mean: Optional[np.ndarray] = None
        self._pca_VT_k: Optional[np.ndarray] = None
        self._frenet_latent_dim = 0
        if pca_s_mean_path and pca_VT_k_path:
            pca_mean_path = os.path.expanduser(os.path.normpath(pca_s_mean_path))
            pca_vt_path = os.path.expanduser(os.path.normpath(pca_VT_k_path))
            self._pca_s_mean = np.load(pca_mean_path).reshape(-1)
            self._pca_VT_k = np.load(pca_vt_path)
            self._frenet_latent_dim = int(self._pca_VT_k.shape[-1])
        self._url = f'https://s3.amazonaws.com/argoverse/datasets/av2/tars/motion-forecasting/{split}.tar'
        self._num_samples = {
            'train': 199908,
            'val': 24988,
            'test': 24984,
        }[split]
        self._agent_types = ['vehicle', 'pedestrian', 'motorcyclist', 'cyclist', 'bus', 'static', 'background',
                             'construction', 'riderless_bicycle', 'unknown']
        self._agent_categories = ['TRACK_FRAGMENT', 'UNSCORED_TRACK', 'SCORED_TRACK', 'FOCAL_TRACK']
        self._polygon_types = ['VEHICLE', 'BIKE', 'BUS', 'PEDESTRIAN']
        self._polygon_is_intersections = [True, False, None]
        self._point_types = ['DASH_SOLID_YELLOW', 'DASH_SOLID_WHITE', 'DASHED_WHITE', 'DASHED_YELLOW',
                             'DOUBLE_SOLID_YELLOW', 'DOUBLE_SOLID_WHITE', 'DOUBLE_DASH_YELLOW', 'DOUBLE_DASH_WHITE',
                             'SOLID_YELLOW', 'SOLID_WHITE', 'SOLID_DASH_WHITE', 'SOLID_DASH_YELLOW', 'SOLID_BLUE',
                             'NONE', 'UNKNOWN', 'CROSSWALK', 'CENTERLINE']
        self._point_sides = ['LEFT', 'RIGHT', 'CENTER']
        self._polygon_to_polygon_types = ['NONE', 'PRED', 'SUCC', 'LEFT', 'RIGHT']
        super(ArgoverseV2DatasetFrenet, self).__init__(root=root, transform=transform, pre_transform=None, pre_filter=None)
        if self.filter_invalid_route and self._processed_file_names:
            self._dataset_indices = self._load_or_build_valid_route_indices()

    def _valid_route_index_cache_path(self) -> str:
        return os.path.join(self._processed_dir, FRENET_VALID_ROUTE_INDEX_CACHE)

    def _valid_route_index_cache_signature(self) -> Dict[str, Any]:
        return {
            'version': 1,
            'split': self.split,
            'num_processed_files': int(len(self._processed_file_names)),
            'filter_invalid_route': bool(self.filter_invalid_route),
            'require_frenet_target': bool(self.require_frenet_target),
            'min_route_points': 2,
            'prefer_dense': True,
        }

    def _try_load_valid_route_index_cache(self) -> bool:
        cache_path = self._valid_route_index_cache_path()
        if not os.path.isfile(cache_path):
            return False
        try:
            with open(cache_path, 'r', encoding='utf-8') as handle:
                cache = json.load(handle)
        except Exception:
            return False

        signature = self._valid_route_index_cache_signature()
        for key, value in signature.items():
            if cache.get(key) != value:
                return False

        name_to_idx = {name: idx for idx, name in enumerate(self._processed_file_names)}
        dataset_indices: List[int] = []
        for file_name in cache.get('processed_file_names', []):
            idx = name_to_idx.get(file_name)
            if idx is not None:
                dataset_indices.append(idx)
        if not dataset_indices:
            return False

        self._dataset_indices = dataset_indices
        self.route_filter_stats = dict(cache.get('filter_stats', {}))
        self.route_filter_stats['loaded_from_valid_route_cache'] = True
        if self.route_filter_verbose:
            print(
                f"[FrenetV3] loaded valid-route index cache: {cache_path} "
                f"num_final={len(dataset_indices)}",
                file=sys.stderr,
            )
        return True

    def _load_or_build_valid_route_indices(self) -> List[int]:
        if self._try_load_valid_route_index_cache():
            return list(self._dataset_indices or [])

        valid_indices, stats = build_valid_route_sample_indices(
            self._processed_dir,
            self._processed_file_names,
            require_frenet_target=self.require_frenet_target,
            verbose=self.route_filter_verbose,
        )
        stats['loaded_from_valid_route_cache'] = False
        self.route_filter_stats = stats
        if self.route_filter_verbose:
            print("[FrenetV3] valid-route filter stats:", file=sys.stderr)
            for stat_key, stat_value in stats.items():
                print(f"  {stat_key}: {stat_value}", file=sys.stderr)

        if stats['num_final'] == 0:
            raise RuntimeError(
                'filter_invalid_route removed all processed samples; '
                f'stats={stats}'
            )

        cache_path = self._valid_route_index_cache_path()
        baked_names = [self._processed_file_names[idx] for idx in valid_indices]
        try:
            with open(cache_path, 'w', encoding='utf-8') as handle:
                json.dump(
                    {
                        **self._valid_route_index_cache_signature(),
                        'processed_file_names': baked_names,
                        'filter_stats': stats,
                    },
                    handle,
                    indent=2,
                )
            if self.route_filter_verbose:
                print(f"[FrenetV3] wrote valid-route index cache: {cache_path}", file=sys.stderr)
        except Exception as exc:
            print(f"[FrenetV3] failed to write valid-route index cache: {exc}", file=sys.stderr)

        return valid_indices

    def _resolve_dataset_index(self, idx: int) -> int:
        if self._dataset_indices is not None:
            return int(self._dataset_indices[idx])
        return int(idx)

    @property
    def raw_dir(self) -> str:
        return self._raw_dir

    @property
    def processed_dir(self) -> str:
        return self._processed_dir

    @property
    def raw_file_names(self) -> Union[str, List[str], Tuple]:
        return self._raw_file_names

    @property
    def processed_file_names(self) -> Union[str, List[str], Tuple]:
        return self._processed_file_names

    # def download(self) -> None:
    #     if not os.path.isfile(os.path.join(self.root, f'{self.split}.tar')):
    #         print(f'Downloading {self._url}', file=sys.stderr)
    #         request.urlretrieve(self._url, os.path.join(self.root, f'{self.split}.tar'))
    #     if os.path.isdir(os.path.join(self.root, self.split)):
    #         shutil.rmtree(os.path.join(self.root, self.split))
    #     if os.path.isdir(self.raw_dir):
    #         shutil.rmtree(self.raw_dir)
    #     os.makedirs(self.raw_dir)
    #     extract_tar(path=os.path.join(self.root, f'{self.split}.tar'), folder=self.raw_dir, mode='r')
    #     self._raw_file_names = [name for name in os.listdir(os.path.join(self.raw_dir, self.split)) if
    #                             os.path.isdir(os.path.join(self.raw_dir, self.split, name))]
    #     for raw_file_name in self.raw_file_names:
    #         shutil.move(os.path.join(self.raw_dir, self.split, raw_file_name), self.raw_dir)
    #     os.rmdir(os.path.join(self.raw_dir, self.split))

    def find_agent_idx_by_track_id(self, agent_data: Dict[str, Any], track_id: str) -> int:
        id_list = agent_data["id"]
        return id_list.index(track_id)

    def bake_route_features(
        self,
        route_sample: Dict[str, Any],
        agent_data: Dict[str, Any],
        focal_agent_idx: int,
    ) -> Dict[str, Any]:
        """Bake focal route/Frenet training fields into a standalone route dict."""
        hist_step = self.num_historical_steps - 1
        origin = agent_data["position"][focal_agent_idx, hist_step, :2].detach().cpu().numpy()
        heading = float(agent_data["heading"][focal_agent_idx, hist_step].item())

        future_progress_m = compute_future_progress_m(route_sample, self.num_historical_steps)
        if future_progress_m is None:
            future_progress_m = 0.0

        route_centerline = np.asarray(route_sample["route_centerline"], dtype=np.float64)
        route_length_m = float(polyline_length(route_centerline)) if route_centerline.shape[0] >= 2 else 0.0
        projection = route_sample.get("projection", {})
        s_full = projection.get("s_m")
        if s_full is None:
            s0 = 0.0
            route_remaining_len_m = route_length_m
        else:
            s_full = np.asarray(s_full, dtype=np.float64).reshape(-1)
            sample_hist_steps = int(route_sample.get("num_history_steps", self.num_historical_steps))
            if sample_hist_steps <= 0 or sample_hist_steps > s_full.shape[0]:
                sample_hist_steps = self.num_historical_steps
            s0 = float(s_full[sample_hist_steps - 1])
            route_remaining_len_m = max(0.0, route_length_m - s0)

        route_points_xy, route_mask, route_s = sample_route_from_s(
            route_centerline=route_centerline,
            s0=s0,
            horizon_m=self.route_horizon_m,
            num_points=self.num_route_points,
        )
        route_points_local = transform_points_to_agent_frame(route_points_xy, origin, heading)

        route_dense_xy, route_dense_s, route_dense_mask = sample_dense_route_from_s(
            route_centerline=route_centerline,
            s0=s0,
            horizon_m=self.dense_route_horizon_m,
            step_m=self.dense_route_step_m,
            max_points=self.max_dense_route_points,
        )
        route_dense_local = transform_points_to_agent_frame(route_dense_xy, origin, heading)

        x_frenet = route_sample.get("future_frenet", {}).get("x_frenet")
        if x_frenet is None:
            raise ValueError("future_frenet.x_frenet is required for route baking")
        x_frenet_arr = np.asarray(x_frenet, dtype=np.float64).reshape(-1)
        if x_frenet_arr.shape[0] != 2 * self.num_future_steps:
            raise ValueError(
                f"unexpected x_frenet dim {x_frenet_arr.shape[0]}, expected {2 * self.num_future_steps}"
            )

        route_dict: Dict[str, Any] = {
            "focal_agent_idx": int(focal_agent_idx),
            "focal_track_id": str(route_sample.get("track_id", agent_data["id"][focal_agent_idx])),
            "has_route": torch.tensor(True, dtype=torch.bool),
            "has_dense_route": torch.tensor(bool(route_dense_mask.sum() >= 2), dtype=torch.bool),
            "has_frenet_target": torch.tensor(True, dtype=torch.bool),
            "route_points": torch.from_numpy(route_points_local).float(),
            "route_points_xy": torch.from_numpy(route_points_xy).float(),
            "route_mask": torch.from_numpy(route_mask),
            "route_s": torch.from_numpy(route_s).float(),
            "route_intent": torch.tensor(
                ROUTE_INTENT_TO_ID.get(str(route_sample.get("route_intent", "unknown")), 0),
                dtype=torch.int64,
            ),
            "history_s0": torch.tensor(float(s0), dtype=torch.float32),
            "route_dense_points": torch.from_numpy(route_dense_local).float(),
            "route_dense_points_xy": torch.from_numpy(route_dense_xy).float(),
            "route_dense_mask": torch.from_numpy(route_dense_mask),
            "route_dense_s": torch.from_numpy(route_dense_s).float(),
            "target_frenet": torch.from_numpy(x_frenet_arr).float(),
            "route_horizon_m": torch.tensor(float(self.route_horizon_m), dtype=torch.float32),
            "route_remaining_len_m": torch.tensor(float(route_remaining_len_m), dtype=torch.float32),
            "future_progress_m": torch.tensor(float(future_progress_m), dtype=torch.float32),
            "target_exceeds_route_horizon": torch.tensor(False, dtype=torch.bool),
        }
        if self._pca_s_mean is not None and self._pca_VT_k is not None:
            z_frenet = (x_frenet_arr - self._pca_s_mean) @ self._pca_VT_k
            route_dict["target_frenet_latent"] = torch.from_numpy(z_frenet).float()
        return route_dict

    def _init_per_agent_route_fields(self, num_agents: int) -> Dict[str, torch.Tensor]:
        """Allocate per-agent route tensors (defaults: zeros / False) for one scenario."""
        P = self.num_route_points
        D = self.max_dense_route_points
        F2 = 2 * self.num_future_steps
        fields: Dict[str, torch.Tensor] = {
            "has_route": torch.zeros(num_agents, dtype=torch.bool),
            "has_dense_route": torch.zeros(num_agents, dtype=torch.bool),
            "has_frenet_target": torch.zeros(num_agents, dtype=torch.bool),
            "route_points": torch.zeros(num_agents, P, 2, dtype=torch.float),
            "route_points_xy": torch.zeros(num_agents, P, 2, dtype=torch.float),
            "route_mask": torch.zeros(num_agents, P, dtype=torch.bool),
            "route_s": torch.zeros(num_agents, P, dtype=torch.float),
            "route_intent": torch.zeros(num_agents, dtype=torch.int64),
            "history_s0": torch.zeros(num_agents, dtype=torch.float),
            "route_dense_points": torch.zeros(num_agents, D, 2, dtype=torch.float),
            "route_dense_points_xy": torch.zeros(num_agents, D, 2, dtype=torch.float),
            "route_dense_mask": torch.zeros(num_agents, D, dtype=torch.bool),
            "route_dense_s": torch.zeros(num_agents, D, dtype=torch.float),
            "target_frenet": torch.zeros(num_agents, F2, dtype=torch.float),
            "route_horizon_m": torch.zeros(num_agents, dtype=torch.float),
            "route_remaining_len_m": torch.zeros(num_agents, dtype=torch.float),
            "future_progress_m": torch.zeros(num_agents, dtype=torch.float),
            "target_exceeds_route_horizon": torch.zeros(num_agents, dtype=torch.bool),
        }
        if self._pca_s_mean is not None and self._pca_VT_k is not None:
            fields["target_frenet_latent"] = torch.zeros(
                num_agents, self._frenet_latent_dim, dtype=torch.float
            )
        return fields

    def bake_scenario_agent_routes(
        self,
        scenario_samples: List[Dict[str, Any]],
        agent_data: Dict[str, Any],
    ) -> Tuple[Dict[str, torch.Tensor], int, int]:
        """Bake per-agent route fields for all agents in one scenario (joint prediction).

        Returns ``(per_agent_fields, num_baked, num_failed)``. Each route-bearing
        agent gets its row filled; other agents keep zero defaults with
        ``has_route=False`` so ``find_focal_agent_indices`` selects only the baked ones.
        """
        num_agents = int(agent_data["num_nodes"])
        fields = self._init_per_agent_route_fields(num_agents)
        num_baked = 0
        num_failed = 0

        for route_sample in scenario_samples:
            focal_track_id = str(route_sample["track_id"])
            try:
                focal_agent_idx = self.find_agent_idx_by_track_id(agent_data, focal_track_id)
                route_dict = self.bake_route_features(route_sample, agent_data, focal_agent_idx)
            except Exception as exc:
                num_failed += 1
                print(
                    f"[FrenetMA] skip agent scenario route track_id={focal_track_id}: {exc}",
                    file=sys.stderr,
                )
                continue

            for key, tensor in fields.items():
                value = route_dict.get(key)
                if value is None:
                    continue
                tensor[focal_agent_idx] = value
            num_baked += 1

        return fields, num_baked, num_failed

    def process(self) -> None:
        os.makedirs(self.processed_dir, exist_ok=True)
        with open(self.frenet_sample_pkl_path, 'rb') as f:
            frenet_sample_list = pickle.load(f)

        # Group samples by scenario: one processed pkl per scenario, routes for all agents.
        samples_by_scenario: Dict[str, List[Dict[str, Any]]] = {}
        for route_sample in frenet_sample_list:
            if not route_sample.get("success", True):
                continue
            scenario_id = str(route_sample["scenario_id"])
            samples_by_scenario.setdefault(scenario_id, []).append(route_sample)

        written_names: List[str] = []
        num_skipped_scenarios = 0
        num_total_baked_agents = 0

        for scenario_id, scenario_samples in tqdm(
            samples_by_scenario.items(),
            desc="Process scenario data",
            total=len(samples_by_scenario),
        ):
            raw_scenario_dir = os.path.join(self.raw_dir, scenario_id)
            if not os.path.isdir(raw_scenario_dir):
                num_skipped_scenarios += 1
                continue

            try:
                df = pd.read_parquet(os.path.join(raw_scenario_dir, f'scenario_{scenario_id}.parquet'))
                map_dir = Path(raw_scenario_dir)
                map_path = map_dir / sorted(map_dir.glob('log_map_archive_*.json'))[0]
                map_data = read_json_file(map_path)
                centerlines = {
                    lane_segment['id']: Polyline.from_json_data(lane_segment['centerline'])
                    for lane_segment in map_data['lane_segments'].values()
                }
                map_api = ArgoverseStaticMap.from_json(map_path)

                agent_data = self.get_agent_features(df)
                per_agent_routes, num_baked, _ = self.bake_scenario_agent_routes(
                    scenario_samples, agent_data,
                )
                if num_baked == 0:
                    num_skipped_scenarios += 1
                    print(
                        f"[FrenetMA] skip scenario_id={scenario_id}: no agent routes baked",
                        file=sys.stderr,
                    )
                    continue
                agent_data.update(per_agent_routes)

                data = {
                    'scenario_id': self.get_scenario_id(df),
                    'city': self.get_city(df),
                    'agent': agent_data,
                }
                data.update(self.get_map_features(map_api, centerlines))

                out_name = f'{scenario_id}.pkl'
                with open(os.path.join(self.processed_dir, out_name), 'wb') as handle:
                    pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)
                written_names.append(out_name)
                num_total_baked_agents += num_baked
            except Exception as exc:
                num_skipped_scenarios += 1
                print(f"[FrenetMA] skip scenario_id={scenario_id}: {exc}", file=sys.stderr)

        self._processed_file_names = written_names
        print(
            f"[FrenetMA] wrote {len(written_names)} scenario pkls "
            f"({num_total_baked_agents} baked agents) to {self.processed_dir}; "
            f"skipped_scenarios={num_skipped_scenarios}",
            file=sys.stderr,
        )

    @staticmethod
    def get_scenario_id(df: pd.DataFrame) -> str:
        return df['scenario_id'].values[0]

    @staticmethod
    def get_city(df: pd.DataFrame) -> str:
        return df['city'].values[0]

    def get_agent_features(self, df: pd.DataFrame) -> Dict[str, Any]:
        if not self.predict_unseen_agents:  # filter out agents that are unseen during the historical time steps
            historical_df = df[df['timestep'] < self.num_historical_steps]
            agent_ids = list(historical_df['track_id'].unique())
            df = df[df['track_id'].isin(agent_ids)]
        else:
            agent_ids = list(df['track_id'].unique())

        num_agents = len(agent_ids)
        av_idx = agent_ids.index('AV')

        # initialization
        valid_mask = torch.zeros(num_agents, self.num_steps, dtype=torch.bool)
        current_valid_mask = torch.zeros(num_agents, dtype=torch.bool)
        predict_mask = torch.zeros(num_agents, self.num_steps, dtype=torch.bool)
        agent_id: List[Optional[str]] = [None] * num_agents
        agent_type = torch.zeros(num_agents, dtype=torch.uint8)
        agent_category = torch.zeros(num_agents, dtype=torch.uint8)
        position = torch.zeros(num_agents, self.num_steps, self.dim, dtype=torch.float)
        heading = torch.zeros(num_agents, self.num_steps, dtype=torch.float)
        velocity = torch.zeros(num_agents, self.num_steps, self.dim, dtype=torch.float)

        for track_id, track_df in df.groupby('track_id'):
            agent_idx = agent_ids.index(track_id)
            agent_steps = track_df['timestep'].values

            valid_mask[agent_idx, agent_steps] = True
            current_valid_mask[agent_idx] = valid_mask[agent_idx, self.num_historical_steps - 1]
            predict_mask[agent_idx, agent_steps] = True
            if self.vector_repr:  # a time step t is valid only when both t and t-1 are valid
                valid_mask[agent_idx, 1: self.num_historical_steps] = (
                        valid_mask[agent_idx, :self.num_historical_steps - 1] &
                        valid_mask[agent_idx, 1: self.num_historical_steps])
                valid_mask[agent_idx, 0] = False
            predict_mask[agent_idx, :self.num_historical_steps] = False
            if not current_valid_mask[agent_idx]:
                predict_mask[agent_idx, self.num_historical_steps:] = False

            agent_id[agent_idx] = track_id
            agent_type[agent_idx] = self._agent_types.index(track_df['object_type'].values[0])
            agent_category[agent_idx] = track_df['object_category'].values[0]
            position[agent_idx, agent_steps, :2] = torch.from_numpy(np.stack([track_df['position_x'].values,
                                                                              track_df['position_y'].values],
                                                                             axis=-1)).float()
            heading[agent_idx, agent_steps] = torch.from_numpy(track_df['heading'].values).float()
            velocity[agent_idx, agent_steps, :2] = torch.from_numpy(np.stack([track_df['velocity_x'].values,
                                                                              track_df['velocity_y'].values],
                                                                             axis=-1)).float()

        if self.split == 'test':
            predict_mask[current_valid_mask
                         | (agent_category == 2)
                         | (agent_category == 3), self.num_historical_steps:] = True

        return {
            'num_nodes': num_agents,
            'av_index': av_idx,
            'valid_mask': valid_mask,
            'predict_mask': predict_mask,
            'id': agent_id,
            'type': agent_type,
            'category': agent_category,
            'position': position,
            'heading': heading,
            'velocity': velocity,
        }

    def get_map_features(self,
                         map_api: ArgoverseStaticMap,
                         centerlines: Mapping[str, Polyline]) -> Dict[Union[str, Tuple[str, str, str]], Any]:
        lane_segment_ids = map_api.get_scenario_lane_segment_ids()
        cross_walk_ids = list(map_api.vector_pedestrian_crossings.keys())
        polygon_ids = lane_segment_ids + cross_walk_ids
        num_polygons = len(lane_segment_ids) + len(cross_walk_ids) * 2

        # initialization
        polygon_position = torch.zeros(num_polygons, self.dim, dtype=torch.float)
        polygon_orientation = torch.zeros(num_polygons, dtype=torch.float)
        polygon_height = torch.zeros(num_polygons, dtype=torch.float)
        polygon_type = torch.zeros(num_polygons, dtype=torch.uint8)
        polygon_is_intersection = torch.zeros(num_polygons, dtype=torch.uint8)
        point_position: List[Optional[torch.Tensor]] = [None] * num_polygons
        point_orientation: List[Optional[torch.Tensor]] = [None] * num_polygons
        point_magnitude: List[Optional[torch.Tensor]] = [None] * num_polygons
        point_height: List[Optional[torch.Tensor]] = [None] * num_polygons
        point_type: List[Optional[torch.Tensor]] = [None] * num_polygons
        point_side: List[Optional[torch.Tensor]] = [None] * num_polygons

        for lane_segment in map_api.get_scenario_lane_segments():
            lane_segment_idx = polygon_ids.index(lane_segment.id)
            centerline = torch.from_numpy(centerlines[lane_segment.id].xyz).float()
            polygon_position[lane_segment_idx] = centerline[0, :self.dim]
            polygon_orientation[lane_segment_idx] = torch.atan2(centerline[1, 1] - centerline[0, 1],
                                                                centerline[1, 0] - centerline[0, 0])
            polygon_height[lane_segment_idx] = centerline[1, 2] - centerline[0, 2]
            polygon_type[lane_segment_idx] = self._polygon_types.index(lane_segment.lane_type.value)
            polygon_is_intersection[lane_segment_idx] = self._polygon_is_intersections.index(
                lane_segment.is_intersection)

            left_boundary = torch.from_numpy(lane_segment.left_lane_boundary.xyz).float()
            right_boundary = torch.from_numpy(lane_segment.right_lane_boundary.xyz).float()
            point_position[lane_segment_idx] = torch.cat([left_boundary[:-1, :self.dim],
                                                          right_boundary[:-1, :self.dim],
                                                          centerline[:-1, :self.dim]], dim=0)
            left_vectors = left_boundary[1:] - left_boundary[:-1]
            right_vectors = right_boundary[1:] - right_boundary[:-1]
            center_vectors = centerline[1:] - centerline[:-1]
            point_orientation[lane_segment_idx] = torch.cat([torch.atan2(left_vectors[:, 1], left_vectors[:, 0]),
                                                             torch.atan2(right_vectors[:, 1], right_vectors[:, 0]),
                                                             torch.atan2(center_vectors[:, 1], center_vectors[:, 0])],
                                                            dim=0)
            point_magnitude[lane_segment_idx] = torch.norm(torch.cat([left_vectors[:, :2],
                                                                      right_vectors[:, :2],
                                                                      center_vectors[:, :2]], dim=0), p=2, dim=-1)
            point_height[lane_segment_idx] = torch.cat([left_vectors[:, 2], right_vectors[:, 2], center_vectors[:, 2]],
                                                       dim=0)
            left_type = self._point_types.index(lane_segment.left_mark_type.value)
            right_type = self._point_types.index(lane_segment.right_mark_type.value)
            center_type = self._point_types.index('CENTERLINE')
            point_type[lane_segment_idx] = torch.cat(
                [torch.full((len(left_vectors),), left_type, dtype=torch.uint8),
                 torch.full((len(right_vectors),), right_type, dtype=torch.uint8),
                 torch.full((len(center_vectors),), center_type, dtype=torch.uint8)], dim=0)
            point_side[lane_segment_idx] = torch.cat(
                [torch.full((len(left_vectors),), self._point_sides.index('LEFT'), dtype=torch.uint8),
                 torch.full((len(right_vectors),), self._point_sides.index('RIGHT'), dtype=torch.uint8),
                 torch.full((len(center_vectors),), self._point_sides.index('CENTER'), dtype=torch.uint8)], dim=0)

        for crosswalk in map_api.get_scenario_ped_crossings():
            crosswalk_idx = polygon_ids.index(crosswalk.id)
            edge1 = torch.from_numpy(crosswalk.edge1.xyz).float()
            edge2 = torch.from_numpy(crosswalk.edge2.xyz).float()
            start_position = (edge1[0] + edge2[0]) / 2
            end_position = (edge1[-1] + edge2[-1]) / 2
            polygon_position[crosswalk_idx] = start_position[:self.dim]
            polygon_position[crosswalk_idx + len(cross_walk_ids)] = end_position[:self.dim]
            polygon_orientation[crosswalk_idx] = torch.atan2((end_position - start_position)[1],
                                                             (end_position - start_position)[0])
            polygon_orientation[crosswalk_idx + len(cross_walk_ids)] = torch.atan2((start_position - end_position)[1],
                                                                                   (start_position - end_position)[0])
            polygon_height[crosswalk_idx] = end_position[2] - start_position[2]
            polygon_height[crosswalk_idx + len(cross_walk_ids)] = start_position[2] - end_position[2]
            polygon_type[crosswalk_idx] = self._polygon_types.index('PEDESTRIAN')
            polygon_type[crosswalk_idx + len(cross_walk_ids)] = self._polygon_types.index('PEDESTRIAN')
            polygon_is_intersection[crosswalk_idx] = self._polygon_is_intersections.index(None)
            polygon_is_intersection[crosswalk_idx + len(cross_walk_ids)] = self._polygon_is_intersections.index(None)

            if side_to_directed_lineseg((edge1[0] + edge1[-1]) / 2, start_position, end_position) == 'LEFT':
                left_boundary = edge1
                right_boundary = edge2
            else:
                left_boundary = edge2
                right_boundary = edge1
            num_centerline_points = math.ceil(torch.norm(end_position - start_position, p=2, dim=-1).item() / 2.0) + 1
            centerline = torch.from_numpy(
                compute_midpoint_line(left_ln_boundary=left_boundary.numpy(),
                                      right_ln_boundary=right_boundary.numpy(),
                                      num_interp_pts=int(num_centerline_points))[0]).float()

            point_position[crosswalk_idx] = torch.cat([left_boundary[:-1, :self.dim],
                                                       right_boundary[:-1, :self.dim],
                                                       centerline[:-1, :self.dim]], dim=0)
            point_position[crosswalk_idx + len(cross_walk_ids)] = torch.cat(
                [right_boundary.flip(dims=[0])[:-1, :self.dim],
                 left_boundary.flip(dims=[0])[:-1, :self.dim],
                 centerline.flip(dims=[0])[:-1, :self.dim]], dim=0)
            left_vectors = left_boundary[1:] - left_boundary[:-1]
            right_vectors = right_boundary[1:] - right_boundary[:-1]
            center_vectors = centerline[1:] - centerline[:-1]
            point_orientation[crosswalk_idx] = torch.cat(
                [torch.atan2(left_vectors[:, 1], left_vectors[:, 0]),
                 torch.atan2(right_vectors[:, 1], right_vectors[:, 0]),
                 torch.atan2(center_vectors[:, 1], center_vectors[:, 0])], dim=0)
            point_orientation[crosswalk_idx + len(cross_walk_ids)] = torch.cat(
                [torch.atan2(-right_vectors.flip(dims=[0])[:, 1], -right_vectors.flip(dims=[0])[:, 0]),
                 torch.atan2(-left_vectors.flip(dims=[0])[:, 1], -left_vectors.flip(dims=[0])[:, 0]),
                 torch.atan2(-center_vectors.flip(dims=[0])[:, 1], -center_vectors.flip(dims=[0])[:, 0])], dim=0)
            point_magnitude[crosswalk_idx] = torch.norm(torch.cat([left_vectors[:, :2],
                                                                   right_vectors[:, :2],
                                                                   center_vectors[:, :2]], dim=0), p=2, dim=-1)
            point_magnitude[crosswalk_idx + len(cross_walk_ids)] = torch.norm(
                torch.cat([-right_vectors.flip(dims=[0])[:, :2],
                           -left_vectors.flip(dims=[0])[:, :2],
                           -center_vectors.flip(dims=[0])[:, :2]], dim=0), p=2, dim=-1)
            point_height[crosswalk_idx] = torch.cat([left_vectors[:, 2], right_vectors[:, 2], center_vectors[:, 2]],
                                                    dim=0)
            point_height[crosswalk_idx + len(cross_walk_ids)] = torch.cat(
                [-right_vectors.flip(dims=[0])[:, 2],
                 -left_vectors.flip(dims=[0])[:, 2],
                 -center_vectors.flip(dims=[0])[:, 2]], dim=0)
            crosswalk_type = self._point_types.index('CROSSWALK')
            center_type = self._point_types.index('CENTERLINE')
            point_type[crosswalk_idx] = torch.cat([
                torch.full((len(left_vectors),), crosswalk_type, dtype=torch.uint8),
                torch.full((len(right_vectors),), crosswalk_type, dtype=torch.uint8),
                torch.full((len(center_vectors),), center_type, dtype=torch.uint8)], dim=0)
            point_type[crosswalk_idx + len(cross_walk_ids)] = torch.cat(
                [torch.full((len(right_vectors),), crosswalk_type, dtype=torch.uint8),
                 torch.full((len(left_vectors),), crosswalk_type, dtype=torch.uint8),
                 torch.full((len(center_vectors),), center_type, dtype=torch.uint8)], dim=0)
            point_side[crosswalk_idx] = torch.cat(
                [torch.full((len(left_vectors),), self._point_sides.index('LEFT'), dtype=torch.uint8),
                 torch.full((len(right_vectors),), self._point_sides.index('RIGHT'), dtype=torch.uint8),
                 torch.full((len(center_vectors),), self._point_sides.index('CENTER'), dtype=torch.uint8)], dim=0)
            point_side[crosswalk_idx + len(cross_walk_ids)] = torch.cat(
                [torch.full((len(right_vectors),), self._point_sides.index('LEFT'), dtype=torch.uint8),
                 torch.full((len(left_vectors),), self._point_sides.index('RIGHT'), dtype=torch.uint8),
                 torch.full((len(center_vectors),), self._point_sides.index('CENTER'), dtype=torch.uint8)], dim=0)

        num_points = torch.tensor([point.size(0) for point in point_position], dtype=torch.long)
        point_to_polygon_edge_index = torch.stack(
            [torch.arange(num_points.sum(), dtype=torch.long),
             torch.arange(num_polygons, dtype=torch.long).repeat_interleave(num_points)], dim=0)
        polygon_to_polygon_edge_index = []
        polygon_to_polygon_type = []
        for lane_segment in map_api.get_scenario_lane_segments():
            lane_segment_idx = polygon_ids.index(lane_segment.id)
            pred_inds = []
            for pred in lane_segment.predecessors:
                pred_idx = safe_list_index(polygon_ids, pred)
                if pred_idx is not None:
                    pred_inds.append(pred_idx)
            if len(pred_inds) != 0:
                polygon_to_polygon_edge_index.append(
                    torch.stack([torch.tensor(pred_inds, dtype=torch.long),
                                 torch.full((len(pred_inds),), lane_segment_idx, dtype=torch.long)], dim=0))
                polygon_to_polygon_type.append(
                    torch.full((len(pred_inds),), self._polygon_to_polygon_types.index('PRED'), dtype=torch.uint8))
            succ_inds = []
            for succ in lane_segment.successors:
                succ_idx = safe_list_index(polygon_ids, succ)
                if succ_idx is not None:
                    succ_inds.append(succ_idx)
            if len(succ_inds) != 0:
                polygon_to_polygon_edge_index.append(
                    torch.stack([torch.tensor(succ_inds, dtype=torch.long),
                                 torch.full((len(succ_inds),), lane_segment_idx, dtype=torch.long)], dim=0))
                polygon_to_polygon_type.append(
                    torch.full((len(succ_inds),), self._polygon_to_polygon_types.index('SUCC'), dtype=torch.uint8))
            if lane_segment.left_neighbor_id is not None:
                left_idx = safe_list_index(polygon_ids, lane_segment.left_neighbor_id)
                if left_idx is not None:
                    polygon_to_polygon_edge_index.append(
                        torch.tensor([[left_idx], [lane_segment_idx]], dtype=torch.long))
                    polygon_to_polygon_type.append(
                        torch.tensor([self._polygon_to_polygon_types.index('LEFT')], dtype=torch.uint8))
            if lane_segment.right_neighbor_id is not None:
                right_idx = safe_list_index(polygon_ids, lane_segment.right_neighbor_id)
                if right_idx is not None:
                    polygon_to_polygon_edge_index.append(
                        torch.tensor([[right_idx], [lane_segment_idx]], dtype=torch.long))
                    polygon_to_polygon_type.append(
                        torch.tensor([self._polygon_to_polygon_types.index('RIGHT')], dtype=torch.uint8))
        if len(polygon_to_polygon_edge_index) != 0:
            polygon_to_polygon_edge_index = torch.cat(polygon_to_polygon_edge_index, dim=1)
            polygon_to_polygon_type = torch.cat(polygon_to_polygon_type, dim=0)
        else:
            polygon_to_polygon_edge_index = torch.tensor([[], []], dtype=torch.long)
            polygon_to_polygon_type = torch.tensor([], dtype=torch.uint8)

        map_data = {
            'map_polygon': {},
            'map_point': {},
            ('map_point', 'to', 'map_polygon'): {},
            ('map_polygon', 'to', 'map_polygon'): {},
        }
        map_data['map_polygon']['num_nodes'] = num_polygons
        map_data['map_polygon']['position'] = polygon_position
        map_data['map_polygon']['orientation'] = polygon_orientation
        if self.dim == 3:
            map_data['map_polygon']['height'] = polygon_height
        map_data['map_polygon']['type'] = polygon_type
        map_data['map_polygon']['is_intersection'] = polygon_is_intersection
        if len(num_points) == 0:
            map_data['map_point']['num_nodes'] = 0
            map_data['map_point']['position'] = torch.tensor([], dtype=torch.float)
            map_data['map_point']['orientation'] = torch.tensor([], dtype=torch.float)
            map_data['map_point']['magnitude'] = torch.tensor([], dtype=torch.float)
            if self.dim == 3:
                map_data['map_point']['height'] = torch.tensor([], dtype=torch.float)
            map_data['map_point']['type'] = torch.tensor([], dtype=torch.uint8)
            map_data['map_point']['side'] = torch.tensor([], dtype=torch.uint8)
        else:
            map_data['map_point']['num_nodes'] = num_points.sum().item()
            map_data['map_point']['position'] = torch.cat(point_position, dim=0)
            map_data['map_point']['orientation'] = torch.cat(point_orientation, dim=0)
            map_data['map_point']['magnitude'] = torch.cat(point_magnitude, dim=0)
            if self.dim == 3:
                map_data['map_point']['height'] = torch.cat(point_height, dim=0)
            map_data['map_point']['type'] = torch.cat(point_type, dim=0)
            map_data['map_point']['side'] = torch.cat(point_side, dim=0)
        map_data['map_point', 'to', 'map_polygon']['edge_index'] = point_to_polygon_edge_index
        map_data['map_polygon', 'to', 'map_polygon']['edge_index'] = polygon_to_polygon_edge_index
        map_data['map_polygon', 'to', 'map_polygon']['type'] = polygon_to_polygon_type

        return map_data

    def len(self) -> int:
        if self._dataset_indices is not None:
            return len(self._dataset_indices)
        if self._processed_file_names:
            return len(self._processed_file_names)
        return self._num_samples

    def get(self, idx: int) -> HeteroData:
        dataset_idx = self._resolve_dataset_index(idx)
        with open(self.processed_paths[dataset_idx], 'rb') as handle:
            raw = pickle.load(handle)
        if self.filter_invalid_route and not sample_has_valid_route(
            raw,
            require_frenet_target=self.require_frenet_target,
        ):
            raise RuntimeError(
                f'processed sample idx={dataset_idx} failed route validation at load time; '
                'rebuild valid-route index cache or rebake processed pkls'
            )
        route_data = raw.get('route')
        graph_payload = {key: value for key, value in raw.items() if key != 'route'}
        data = HeteroData(graph_payload)
        if route_data is not None:
            data['route'] = prepare_route_node_storage(route_data)
        return data

    # def _download(self) -> None:
    #     # if complete raw/processed files exist, skip downloading
    #     if ((os.path.isdir(self.raw_dir) and len(self.raw_file_names) == len(self)) or
    #             (os.path.isdir(self.processed_dir) and len(self.processed_file_names) == len(self))):
    #         return
    #     self._processed_file_names = []
    #     self.download()

    # def _process(self) -> None:
    #     # if complete processed files exist, skip processing
    #     if os.path.isdir(self.processed_dir) and len(self.processed_file_names) == len(self):
    #         return
    #     print('Processing...', file=sys.stderr)
    #     if os.path.isdir(self.processed_dir):
    #         for name in os.listdir(self.processed_dir):
    #             if name.endswith(('pkl', 'pickle')):
    #                 os.remove(os.path.join(self.processed_dir, name))
    #     else:
    #         os.makedirs(self.processed_dir)
    #     self._processed_file_names = [f'{raw_file_name}.pkl' for raw_file_name in self.raw_file_names]
    #     self.process()
    #     print('Done!', file=sys.stderr)


