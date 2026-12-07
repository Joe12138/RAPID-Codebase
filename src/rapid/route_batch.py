"""Helpers for reading baked Frenet route fields from HeteroData batches.

Supports:
- v3 baked format: per-graph route tensors under ``data['route']`` (focal-only)
- legacy format: per-agent route tensors under ``data['agent']``
"""
from __future__ import annotations

import os
import pickle
from typing import Any, Dict, List, Mapping, Optional, Tuple

import torch
from torch_geometric.data import HeteroData


_ROUTE_POINT_KEYS = frozenset({
    'route_points',
    'route_points_xy',
    'route_dense_points',
    'route_dense_points_xy',
})
_ROUTE_SEQ_KEYS = frozenset({
    'route_mask',
    'route_s',
    'route_dense_mask',
    'route_dense_s',
})
_ROUTE_VECTOR_KEYS = frozenset({
    'target_frenet',
    'target_frenet_latent',
})
_ROUTE_SCALAR_KEYS = frozenset({
    'has_route',
    'has_dense_route',
    'has_frenet_target',
    'history_s0',
    'route_intent',
    'route_horizon_m',
    'route_remaining_len_m',
    'future_progress_m',
    'target_exceeds_route_horizon',
})


def _get_route_store(data: Any) -> Optional[Any]:
    if data is None:
        return None
    try:
        if 'route' not in data:
            return None
    except (TypeError, AttributeError, KeyError):
        return None
    return data['route']


def _tensor_scalar_bool(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        return bool(value.item())
    return bool(value)


def _route_point_count_from_store(
    route_store: Mapping[str, Any],
    *,
    prefer_dense: bool = True,
) -> Optional[int]:
    if prefer_dense and 'route_dense_mask' in route_store:
        has_dense = route_store.get('has_dense_route')
        if has_dense is None or _tensor_scalar_bool(has_dense):
            mask = route_store['route_dense_mask']
            if isinstance(mask, torch.Tensor):
                if mask.dim() == 2:
                    mask = mask[0]
                return int(mask.sum().item())

    if 'has_route' in route_store and not _tensor_scalar_bool(route_store['has_route']):
        return 0
    if 'route_mask' not in route_store:
        return None
    mask = route_store['route_mask']
    if isinstance(mask, torch.Tensor):
        if mask.dim() == 2:
            mask = mask[0]
        return int(mask.sum().item())
    return None


def _coerce_route_check_data(data: Any) -> Any:
    if isinstance(data, HeteroData):
        return data
    if not isinstance(data, Mapping):
        return data
    graph_payload = {key: value for key, value in data.items() if key != 'route'}
    het = HeteroData(graph_payload)
    route_store = data.get('route')
    if route_store is not None:
        het['route'] = prepare_route_node_storage(route_store)
    return het


def sample_has_valid_route(
    data: Any,
    *,
    prefer_dense: bool = True,
    min_route_points: int = 2,
    require_frenet_target: bool = False,
) -> bool:
    """Return True when every focal graph has a valid route (same rule as route prior)."""
    data = _coerce_route_check_data(data)
    if not has_route_data(data):
        return False
    agent = data['agent']
    focal_indices = find_focal_agent_indices(agent)
    if int(focal_indices.numel()) == 0:
        return False
    graph_mask = torch.ones(focal_indices.numel(), dtype=torch.bool, device=focal_indices.device)
    try:
        route_valid = compute_focal_route_valid_mask(
            data,
            focal_indices,
            graph_mask=graph_mask,
            prefer_dense=prefer_dense,
            min_route_points=min_route_points,
            device=focal_indices.device,
        )
    except KeyError:
        return False
    if not bool(route_valid.all()):
        return False
    if require_frenet_target:
        has_frenet_target = get_route_field(
            data, 'has_frenet_target', focal_indices=focal_indices, device=focal_indices.device,
        )
        if has_frenet_target is None or not bool(has_frenet_target.all()):
            return False
    return True


def focal_route_valid_from_store(
    data: Mapping[str, Any],
    *,
    prefer_dense: bool = True,
    min_route_points: int = 2,
) -> bool:
    """Return True when the focal route has at least ``min_route_points`` valid points."""
    return sample_has_valid_route(
        data,
        prefer_dense=prefer_dense,
        min_route_points=min_route_points,
    )


def filter_focal_eval_mask_for_route_prior(
    data: Mapping[str, Any],
    focal_indices: torch.Tensor,
    eval_mask_focal: torch.Tensor,
    *,
    prefer_dense: bool = True,
    min_route_points: int = 2,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Keep only focal rows that pass route-prior validation under the same graph_mask used at train time."""
    if device is None:
        device = focal_indices.device
    eval_mask = eval_mask_focal.to(device=device, dtype=torch.bool).clone()
    if not bool(eval_mask.any()):
        return eval_mask

    while True:
        route_valid = compute_focal_route_valid_mask(
            data,
            focal_indices,
            graph_mask=eval_mask,
            prefer_dense=prefer_dense,
            min_route_points=min_route_points,
            device=device,
        )
        if bool(route_valid.all()):
            return eval_mask
        active = torch.where(eval_mask)[0]
        if int(active.numel()) != int(route_valid.numel()):
            raise RuntimeError(
                'route valid mask size mismatch while filtering eval focal agents: '
                f'active={int(active.numel())} route_valid={int(route_valid.numel())}'
            )
        eval_mask[active[~route_valid]] = False
        if not bool(eval_mask.any()):
            return eval_mask


def build_valid_route_sample_indices(
    processed_dir: str,
    processed_file_names: List[str],
    *,
    prefer_dense: bool = True,
    min_route_points: int = 2,
    require_frenet_target: bool = False,
    verbose: bool = False,
) -> Tuple[List[int], Dict[str, int]]:
    """Scan processed pkls and keep indices whose focal route passes route-prior validation."""
    valid_indices: List[int] = []
    stats = {
        'original_num_processed': int(len(processed_file_names)),
        'num_invalid_route': 0,
        'num_invalid_frenet_target': 0,
        'num_failed_read': 0,
        'num_final': 0,
    }
    iterator = processed_file_names
    if verbose:
        from tqdm import tqdm
        iterator = tqdm(processed_file_names, desc='Filter invalid route samples', file=__import__('sys').stderr)

    for idx, file_name in enumerate(iterator):
        path = os.path.join(processed_dir, file_name)
        try:
            with open(path, 'rb') as handle:
                raw = pickle.load(handle)
            if sample_has_valid_route(
                raw,
                prefer_dense=prefer_dense,
                min_route_points=min_route_points,
                require_frenet_target=require_frenet_target,
            ):
                valid_indices.append(idx)
            else:
                if require_frenet_target:
                    data_check = _coerce_route_check_data(raw)
                    route_ok = sample_has_valid_route(
                        raw,
                        prefer_dense=prefer_dense,
                        min_route_points=min_route_points,
                        require_frenet_target=False,
                    )
                    if route_ok:
                        stats['num_invalid_frenet_target'] += 1
                    else:
                        stats['num_invalid_route'] += 1
                else:
                    stats['num_invalid_route'] += 1
        except Exception:
            stats['num_failed_read'] += 1

    stats['num_final'] = int(len(valid_indices))
    return valid_indices, stats


def compute_focal_route_valid_mask(
    data: Mapping[str, Any],
    focal_indices: Optional[torch.Tensor] = None,
    graph_mask: Optional[torch.Tensor] = None,
    *,
    prefer_dense: bool = True,
    min_route_points: int = 2,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Per-focal validity mask: has_route and at least ``min_route_points`` route points."""
    agent = data['agent']
    if focal_indices is None:
        focal_indices = find_focal_agent_indices(agent)
    if device is None:
        device = agent['position'].device

    num_focal = int(focal_indices.numel())
    if num_focal == 0:
        return torch.zeros(0, dtype=torch.bool, device=device)

    if graph_mask is None:
        graph_mask = torch.ones(num_focal, dtype=torch.bool, device=focal_indices.device)

    try:
        (
            sparse_route_points,
            sparse_route_s,
            sparse_route_mask,
            route_points,
            route_s,
            route_mask,
            has_route,
            _history_s0,
            _use_dense,
        ) = get_marginal_route_tensors(
            data,
            focal_indices,
            graph_mask,
            prefer_dense=prefer_dense,
            device=device,
        )
    except KeyError:
        return torch.zeros(int(graph_mask.sum().item()), dtype=torch.bool, device=device)

    del sparse_route_points, sparse_route_s, sparse_route_mask, route_points, route_s
    return has_route & (route_mask.sum(dim=-1) >= min_route_points)


def has_baked_route_node(data: Any) -> bool:
    route = _get_route_store(data)
    if route is None:
        return False
    if isinstance(route, Mapping):
        return 'route_points' in route
    return hasattr(route, 'route_points')


def has_legacy_agent_route(agent: Mapping[str, Any]) -> bool:
    return 'route_points' in agent


def has_route_data(data: Mapping[str, Any]) -> bool:
    return has_baked_route_node(data) or has_legacy_agent_route(data['agent'])


def is_v3_baked_processed_dir(processed_dir: Optional[str]) -> bool:
    if not processed_dir:
        return False
    processed_dir = os.path.expanduser(os.path.normpath(processed_dir))
    if not os.path.isdir(processed_dir):
        return False
    pkls = sorted(
        name for name in os.listdir(processed_dir)
        if name.endswith(('pkl', 'pickle')) and os.path.isfile(os.path.join(processed_dir, name))
    )
    if not pkls:
        return False
    with open(os.path.join(processed_dir, pkls[0]), 'rb') as handle:
        raw = pickle.load(handle)
    route = raw.get('route')
    return isinstance(route, dict) and 'route_points' in route


def find_route_focal_agent_indices(agent_data: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Multi-agent: select ALL agents that carry a per-agent baked route.

    Works for both single graphs and PyG-batched graphs because the per-agent
    ``has_route`` mask is concatenated along agents, so ``nonzero`` yields the
    correct global node indices.
    """
    has_route = agent_data.get('has_route')
    if has_route is None:
        return torch.zeros(0, dtype=torch.long, device=agent_data['category'].device)
    if not isinstance(has_route, torch.Tensor):
        has_route = torch.as_tensor(has_route)
    if has_route.dtype != torch.bool:
        has_route = has_route.bool()
    return torch.nonzero(has_route.reshape(-1), as_tuple=False).squeeze(-1)


def find_focal_agent_indices(agent_data: Mapping[str, torch.Tensor]) -> torch.Tensor:
    # Multi-agent legacy format: per-agent route fields on the agent node.
    # Select every agent that has a baked route so all are predicted jointly.
    if 'route_points' in agent_data and 'has_route' in agent_data:
        route_indices = find_route_focal_agent_indices(agent_data)
        if int(route_indices.numel()) > 0:
            return route_indices

    category = agent_data['category']
    if 'batch' in agent_data:
        num_graphs = int(agent_data['batch'][-1].item()) + 1
        focal_indices = []
        ptr = agent_data.get('ptr')
        for graph_idx in range(num_graphs):
            if ptr is not None:
                start = int(ptr[graph_idx].item())
                end = int(ptr[graph_idx + 1].item())
            else:
                start, end = graph_idx, graph_idx + 1
            graph_category = category[start:end]
            focal_mask = graph_category == 3
            if bool(focal_mask.any()):
                focal_indices.append(start + int(torch.nonzero(focal_mask, as_tuple=False)[0, 0].item()))
            else:
                scored_mask = graph_category == 2
                if bool(scored_mask.any()):
                    focal_indices.append(start + int(torch.nonzero(scored_mask, as_tuple=False)[0, 0].item()))
                else:
                    focal_indices.append(start)
        return torch.tensor(focal_indices, dtype=torch.long, device=category.device)
    focal_mask = category == 3
    if bool(focal_mask.any()):
        return torch.nonzero(focal_mask, as_tuple=False).squeeze(-1)
    scored_mask = category == 2
    if bool(scored_mask.any()):
        return torch.nonzero(scored_mask, as_tuple=False).squeeze(-1)
    return torch.zeros(1, dtype=torch.long, device=category.device)


def prepare_route_node_storage(route_dict: Mapping[str, Any]) -> Dict[str, Any]:
    """Add ``num_nodes=1`` and leading batch dims so PyG can collate route node type."""
    out = dict(route_dict)
    if out.get('num_nodes') == 1 and 'route_points' in out:
        route_points = out['route_points']
        if isinstance(route_points, torch.Tensor) and route_points.dim() == 3:
            return out

    out['num_nodes'] = 1
    for key, value in list(out.items()):
        if not isinstance(value, torch.Tensor):
            continue
        if key in _ROUTE_POINT_KEYS and value.dim() == 2:
            out[key] = value.unsqueeze(0)
        elif key in _ROUTE_SEQ_KEYS and value.dim() == 1:
            out[key] = value.unsqueeze(0)
        elif key in _ROUTE_VECTOR_KEYS and value.dim() == 1:
            out[key] = value.unsqueeze(0)
        elif key in _ROUTE_SCALAR_KEYS and value.dim() == 0:
            out[key] = value.unsqueeze(0)
    return out


def _get_route_mapping(data: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    if not has_baked_route_node(data):
        return None
    route = data['route']
    if isinstance(route, Mapping):
        return route
    return route


def get_route_field(
    data: Any,
    key: str,
    *,
    focal_indices: Optional[torch.Tensor] = None,
    graph_mask: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
) -> Optional[torch.Tensor]:
    route = _get_route_mapping(data)
    if route is not None and key in route:
        value = route[key]
        if not isinstance(value, torch.Tensor):
            return value
        if graph_mask is not None:
            value = value[graph_mask]
        if device is not None:
            value = value.to(device)
        return value

    agent = data['agent']
    if key not in agent:
        return None
    if focal_indices is None:
        focal_indices = find_focal_agent_indices(agent)
    value = agent[key][focal_indices]
    if graph_mask is not None:
        value = value[graph_mask]
    if device is not None:
        value = value.to(device)
    return value


def graph_mask_from_agent_eval_mask(
    agent: Mapping[str, torch.Tensor],
    eval_mask: torch.Tensor,
    focal_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if focal_indices is None:
        focal_indices = find_focal_agent_indices(agent)
    return eval_mask[focal_indices]


def get_route_field_for_agent_eval_mask(
    data: Any,
    key: str,
    eval_mask: torch.Tensor,
    focal_indices: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
) -> Optional[torch.Tensor]:
    agent = data['agent']
    if focal_indices is None:
        focal_indices = find_focal_agent_indices(agent)
    graph_mask = graph_mask_from_agent_eval_mask(agent, eval_mask, focal_indices)
    return get_route_field(
        data,
        key,
        focal_indices=focal_indices,
        graph_mask=graph_mask,
        device=device,
    )


def _ensure_route_points_batch(points: torch.Tensor) -> torch.Tensor:
    if points.dim() == 2 and points.shape[-1] == 2:
        return points.unsqueeze(0)
    return points


def _ensure_route_seq_batch(seq: torch.Tensor, batch_size: int) -> torch.Tensor:
    if seq.dim() == 1:
        return seq.unsqueeze(0)
    return seq


def _ensure_route_flag_batch(
    flag: Optional[torch.Tensor],
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    if flag is None:
        return torch.ones(batch_size, dtype=torch.bool, device=device)
    if flag.dim() == 0:
        return flag.reshape(1).expand(batch_size)
    return flag.reshape(-1)


def _pad_route_sequences_to_length(
    points: torch.Tensor,
    s: torch.Tensor,
    mask: torch.Tensor,
    target_len: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad or truncate route sequences so sparse/dense buffers can be mixed per batch row."""
    points = _ensure_route_points_batch(points)
    batch_size, num_pts, _ = points.shape
    s = _ensure_route_seq_batch(s, batch_size)
    mask = _ensure_route_seq_batch(mask, batch_size)

    if num_pts == target_len:
        return points, s, mask

    out_points = points.new_zeros(batch_size, target_len, 2)
    out_s = s.new_zeros(batch_size, target_len)
    out_mask = torch.zeros(batch_size, target_len, dtype=torch.bool, device=mask.device)

    copy_n = min(num_pts, target_len)
    out_points[:, :copy_n] = points[:, :copy_n]
    out_s[:, :copy_n] = s[:, :copy_n]
    out_mask[:, :copy_n] = mask[:, :copy_n]
    if copy_n > 0 and copy_n < target_len:
        out_points[:, copy_n:] = points[:, copy_n - 1:copy_n]
        out_s[:, copy_n:] = s[:, copy_n - 1:copy_n]
    return out_points, out_s, out_mask


def get_marginal_route_tensors(
    data: Any,
    focal_indices: torch.Tensor,
    graph_mask: torch.Tensor,
    *,
    prefer_dense: bool = True,
    device: Optional[torch.device] = None,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    bool,
]:
    """Return sparse/dense route tensors for marginal Frenet projection."""
    sparse_route_points = get_route_field(
        data, 'route_points', focal_indices=focal_indices, graph_mask=graph_mask, device=device,
    )
    sparse_route_s = get_route_field(
        data, 'route_s', focal_indices=focal_indices, graph_mask=graph_mask, device=device,
    )
    sparse_route_mask = get_route_field(
        data, 'route_mask', focal_indices=focal_indices, graph_mask=graph_mask, device=device,
    )
    if sparse_route_points is None or sparse_route_s is None or sparse_route_mask is None:
        raise KeyError('route_points/route_s/route_mask are required for Frenet marginal prior')

    sparse_route_points = _ensure_route_points_batch(sparse_route_points)
    sparse_batch_size = int(sparse_route_points.shape[0])
    sparse_route_s = _ensure_route_seq_batch(sparse_route_s, sparse_batch_size)
    sparse_route_mask = _ensure_route_seq_batch(sparse_route_mask, sparse_batch_size)

    use_dense = prefer_dense and get_route_field(data, 'route_dense_points') is not None
    if use_dense:
        route_points = get_route_field(
            data, 'route_dense_points', focal_indices=focal_indices, graph_mask=graph_mask, device=device,
        )
        route_s = get_route_field(
            data, 'route_dense_s', focal_indices=focal_indices, graph_mask=graph_mask, device=device,
        )
        route_mask = get_route_field(
            data, 'route_dense_mask', focal_indices=focal_indices, graph_mask=graph_mask, device=device,
        )
        has_route = get_route_field(
            data, 'has_dense_route', focal_indices=focal_indices, graph_mask=graph_mask, device=device,
        )
        if has_route is None:
            has_route = get_route_field(
                data, 'has_route', focal_indices=focal_indices, graph_mask=graph_mask, device=device,
            )

        route_points = _ensure_route_points_batch(route_points)
        dense_batch_size = int(route_points.shape[0])
        route_s = _ensure_route_seq_batch(route_s, dense_batch_size)
        route_mask = _ensure_route_seq_batch(route_mask, dense_batch_size)
        has_route = _ensure_route_flag_batch(has_route, dense_batch_size, route_points.device)

        dense_valid = has_route & (route_mask.sum(dim=-1) >= 2)
        if not bool(dense_valid.all()):
            invalid_rows = ~dense_valid
            sparse_has_route = get_route_field(
                data, 'has_route', focal_indices=focal_indices, graph_mask=graph_mask, device=device,
            )
            sparse_has_route = _ensure_route_flag_batch(
                sparse_has_route, sparse_batch_size, sparse_route_points.device,
            )
            if bool(invalid_rows.all()):
                route_points = sparse_route_points
                route_s = sparse_route_s
                route_mask = sparse_route_mask
                has_route = sparse_has_route
                use_dense = False
            else:
                sparse_pts, sparse_s, sparse_m = _pad_route_sequences_to_length(
                    sparse_route_points,
                    sparse_route_s,
                    sparse_route_mask,
                    int(route_points.shape[-2]),
                )
                route_points = route_points.clone()
                route_s = route_s.clone()
                route_mask = route_mask.clone()
                has_route = has_route.clone()
                route_points[invalid_rows] = sparse_pts[invalid_rows]
                route_s[invalid_rows] = sparse_s[invalid_rows]
                route_mask[invalid_rows] = sparse_m[invalid_rows]
                has_route[invalid_rows] = sparse_has_route[invalid_rows]
    else:
        route_points = sparse_route_points
        route_s = sparse_route_s
        route_mask = sparse_route_mask
        has_route = get_route_field(
            data, 'has_route', focal_indices=focal_indices, graph_mask=graph_mask, device=device,
        )
        has_route = _ensure_route_flag_batch(
            has_route, sparse_batch_size, sparse_route_points.device,
        )

    history_s0 = get_route_field(
        data, 'history_s0', focal_indices=focal_indices, graph_mask=graph_mask, device=device,
    )
    if history_s0 is None:
        raise KeyError('history_s0 is required for Frenet marginal prior')
    history_s0 = history_s0.reshape(-1)

    return (
        sparse_route_points,
        sparse_route_s,
        sparse_route_mask,
        route_points,
        route_s,
        route_mask,
        has_route,
        history_s0,
        use_dense,
    )


def extract_route_batch(
    data: Any,
    device: torch.device,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    if not has_route_data(data):
        return None, None, None, None
    focal_indices = find_focal_agent_indices(data['agent'])
    route_points = get_route_field(data, 'route_points', focal_indices=focal_indices, device=device)
    route_mask = get_route_field(data, 'route_mask', focal_indices=focal_indices, device=device)
    has_route = get_route_field(data, 'has_route', focal_indices=focal_indices, device=device)
    has_frenet_target = get_route_field(data, 'has_frenet_target', focal_indices=focal_indices, device=device)
    return route_points, route_mask, has_route, has_frenet_target
