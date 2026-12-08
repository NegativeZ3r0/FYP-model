"""Feature engineering (38-dim nodes, 21-dim edges) and PyG dataset caching.

Implements Section 3.1, Section 3.2, and Listing 1 of FastVulnGNN.pdf.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from tqdm import tqdm

from .config import (
    EDGE_ABLATION_PRESETS,
    EDGE_TYPE_TO_IDX,
    NODE_FEAT_DIM,
    NODE_TYPE_TO_IDX,
    NUM_EDGE_TYPES,
    NUM_NODE_TYPES,
    SYMMETRIC_EDGE_TYPES,
)

_WS_RE = re.compile(r"\s+")
_UNKNOWN_NODE_IDX = NODE_TYPE_TO_IDX["UNKNOWN"]


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def build_node_features_np(nodes: List[Dict[str, Any]]) -> np.ndarray:
    """Build (N, 38) float32 node feature matrix matching Listing 1 of FastVulnGNN."""
    n = len(nodes)
    x = np.zeros((n, NODE_FEAT_DIM), dtype=np.float32)

    for i, node in enumerate(nodes):
        # 1. 33-dim one-hot encoding of CPG node type (_label)
        label = str(node.get("_label") or "UNKNOWN")
        type_idx = NODE_TYPE_TO_IDX.get(label, _UNKNOWN_NODE_IDX)
        x[i, type_idx] = 1.0

        # 2. Normalized code snippet length (whitespace collapsed, truncated to 500)
        raw_code = node.get("code")
        if raw_code:
            norm_code = _WS_RE.sub(" ", str(raw_code)).strip()
            code_len = min(len(norm_code), 500) / 500.0
        else:
            code_len = 0.0

        # 3. Normalized line number (min-max capped at 5000)
        line_num = min(max(_safe_float(node.get("lineNumber"), 0.0), 0.0), 5000.0) / 5000.0

        # 4. Pointer type indicator ('*' in typeFullName)
        type_full = str(node.get("typeFullName") or "")
        is_ptr = 1.0 if "*" in type_full else 0.0

        # 5. External function flag
        is_ext = 1.0 if bool(node.get("isExternal", False)) else 0.0

        # 6. Argument index (capped at 10)
        arg_raw = _safe_float(node.get("argumentIndex"), 0.0)
        arg_idx = min(max(arg_raw, 0.0), 10.0) / 10.0

        x[i, NUM_NODE_TYPES + 0] = code_len
        x[i, NUM_NODE_TYPES + 1] = line_num
        x[i, NUM_NODE_TYPES + 2] = is_ptr
        x[i, NUM_NODE_TYPES + 3] = is_ext
        x[i, NUM_NODE_TYPES + 4] = arg_idx

    return x


def extract_graph_arrays(
    graph_obj: Dict[str, Any],
    allowed_edge_types: Optional[Set[str]] = None,
    add_reverse_edges: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert a Joern MegaVul JSON graph into NumPy (x, edge_index, edge_attr)."""
    nodes = graph_obj.get("nodes") or []
    edges = graph_obj.get("edges") or []

    id_to_idx: Dict[Any, int] = {node.get("id"): i for i, node in enumerate(nodes)}
    x = build_node_features_np(nodes)

    src_list: List[int] = []
    dst_list: List[int] = []
    etype_indices: List[int] = []

    for edge in edges:
        etype = str(edge.get("etype") or "")
        if allowed_edge_types is not None and etype not in allowed_edge_types:
            continue
        e_idx = EDGE_TYPE_TO_IDX.get(etype)
        if e_idx is None:
            continue
        src = id_to_idx.get(edge.get("inNode"))
        dst = id_to_idx.get(edge.get("outNode"))
        if src is None or dst is None:
            continue

        src_list.append(src)
        dst_list.append(dst)
        etype_indices.append(e_idx)

        if add_reverse_edges and etype in SYMMETRIC_EDGE_TYPES and src != dst:
            src_list.append(dst)
            dst_list.append(src)
            etype_indices.append(e_idx)

    num_edges = len(src_list)
    if num_edges == 0:
        edge_index = np.zeros((2, 0), dtype=np.int64)
        edge_attr = np.zeros((0, NUM_EDGE_TYPES), dtype=np.float32)
    else:
        edge_index = np.asarray([src_list, dst_list], dtype=np.int64)
        edge_attr = np.zeros((num_edges, NUM_EDGE_TYPES), dtype=np.float32)
        edge_attr[np.arange(num_edges), etype_indices] = 1.0

    return x, edge_index, edge_attr


def load_split_as_pyg_list(
    prepared_dir: Path,
    split: str,
    edge_filter: str = "all",
    add_reverse_edges: bool = True,
    use_cache: bool = True,
) -> List[Any]:
    """Load a prepared split ('training', 'evaluation', 'testing', or 'testing_imbalanced')
    into memory as a list of PyTorch Geometric Data objects, with on-disk .pt caching.
    """
    import torch
    from torch_geometric.data import Data

    if edge_filter not in EDGE_ABLATION_PRESETS:
        raise ValueError(f"Unknown edge_filter {edge_filter!r}; choose from {sorted(EDGE_ABLATION_PRESETS)}")

    cache_dir = prepared_dir / "cache"
    rev_tag = "rev" if add_reverse_edges else "dir"
    cache_file = cache_dir / f"{split}_{edge_filter}_{rev_tag}.pt"

    if use_cache and cache_file.is_file():
        return torch.load(cache_file, weights_only=False)

    manifest_path = prepared_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Run `python -m src.prepare_dataset` first."
        )

    with manifest_path.open("r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    if split == "testing_imbalanced":
        records = manifest.get("testing_imbalanced")
        if records is None:
            raise ValueError("testing_imbalanced not found in manifest. Re-run prepare_dataset with --keep-natural-imbalance-test.")
    else:
        records = manifest["splits"][split]

    allowed_edges = EDGE_ABLATION_PRESETS[edge_filter]
    data_list: List[Data] = []

    for rec in tqdm(records, desc=f"Building PyG graphs ({split})", unit="graph"):
        gpath = prepared_dir / rec["path"]
        with gpath.open("r", encoding="utf-8") as fh:
            graph_obj = json.load(fh)

        x_np, ei_np, ea_np = extract_graph_arrays(
            graph_obj,
            allowed_edge_types=allowed_edges,
            add_reverse_edges=add_reverse_edges,
        )
        data = Data(
            x=torch.from_numpy(x_np),
            edge_index=torch.from_numpy(ei_np),
            edge_attr=torch.from_numpy(ea_np),
            y=torch.tensor([int(rec["label"])], dtype=torch.long),
        )
        data.org = rec["org"]
        data.cve_id = rec.get("cve_id", "")
        data.cwe_ids = rec.get("cwe_ids", [])
        data.func_name = rec.get("func_name", "")
        data_list.append(data)

    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        torch.save(data_list, cache_file)

    return data_list
