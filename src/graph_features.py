"""Size-invariant & semantic C/C++ feature engineering (38-dim or 118-dim) + PyG caching.

Base 38-dim features (FastVulnGNN Listing 1 + function-relative lineNumber):
  - 33-dim one-hot Joern CPG node type (`_label`)
  - 5 numeric features: code_len, relative line_num in [0,1], is_ptr, is_ext, arg_idx

Optional 80-dim lightweight CPU-friendly C/C++ semantic features (`use_semantic_features=True`):
  - 16 explicit C/C++ security-domain flags (unsafe/bounded memory copy, heap alloc/free,
    format/IO, command exec, null checks, bounds checks, sizeof/len, ptr deref, array index,
    integer arithmetic, unsigned/size_t, casts, error/cleanup returns, concurrency/locks)
  - 64-dim L2-normalized deterministic signed token hash (Weinberger hashing trick) over
    C/C++ API names, operators, and keywords in `code`, `methodFullName`, and `name`.
    Vocabulary-free and 100% deterministic across training and live Docker inference.
"""

from __future__ import annotations

import hashlib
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
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|->|<=|>=|==|!=|<<|>>|\+=|\*=|&&|\|\||[*&\[\]<>+\-/]")
_UNKNOWN_NODE_IDX = NODE_TYPE_TO_IDX["UNKNOWN"]

NUM_SECURITY_FLAGS = 16
DEFAULT_HASH_DIM = 64

# Compiled C/C++ security indicator patterns (16 dims)
_SEC_PATTERNS = (
    # 0: Unsafe unbounded memory/string copy or input
    re.compile(r"\b(strcpy|strcat|sprintf|vsprintf|gets|scanf|sscanf|fscanf|bcopy|wcscpy|wcscat)\b"),
    # 1: Bounded memory/string copy (often still vulnerable if length is unchecked)
    re.compile(r"\b(strncpy|strncat|snprintf|vsnprintf|strlcpy|strlcat|memcpy|memmove|memset|fgets)\b"),
    # 2: Heap / stack allocation
    re.compile(r"\b(malloc|calloc|realloc|alloca|kmalloc|kzalloc|vmalloc|kcalloc|av_malloc|g_malloc|operator\s+new)\b|<operator>\.(array)?[nN]ew"),
    # 3: Heap deallocation (UAF / double-free targets)
    re.compile(r"\b(free|kfree|vfree|av_free|av_freep|g_free|operator\s+delete)\b|<operator>\.(array)?[dD]elete"),
    # 4: Format string / network / file IO
    re.compile(r"\b(printf|fprintf|vprintf|vfprintf|syslog|read|recv|recvfrom|fread|write|send|sendto)\b"),
    # 5: Command / library execution
    re.compile(r"\b(system|popen|execl|execv|execve|execvp|execlp|dlopen)\b"),
    # 6: NULL / zero check
    re.compile(r"\b(NULL|nullptr)\b|(==|!=)\s*0\b|!\s*[A-Za-z_][A-Za-z0-9_]*"),
    # 7: Relational bounds check (<, <=, >, >=)
    re.compile(r"<=|>=|<operator>\.(lessThan|greaterThan|lessEqualsThan|greaterEqualsThan)|(?<![<-])<(?![<-])|(?<![>-])>(?![>-])"),
    # 8: Length / size inspection
    re.compile(r"\b(sizeof|strlen|strnlen|wcslen|ARRAY_SIZE|offsetof)\b"),
    # 9: Pointer dereference
    re.compile(r"->|<operator>\.(indirection|indirectFieldAccess)|\(\s*\*"),
    # 10: Array / buffer indexing
    re.compile(r"\[|<operator>\.(indexAccess|indirectIndexAccess)"),
    # 11: Arithmetic overflow risk (+, *, <<)
    re.compile(r"<operator>\.(addition|multiplication|shiftLeft|assignmentPlus|assignmentMultiplication)|<<|\+=|\*="),
    # 12: Unsigned / integer width types
    re.compile(r"\b(size_t|ssize_t|uint8_t|uint16_t|uint32_t|uint64_t|int32_t|int64_t|unsigned|u8|u16|u32|u64)\b"),
    # 13: Explicit type cast
    re.compile(r"<operator>\.cast|\(\s*(const\s+)?(unsigned\s+)?(char|int|long|short|void|size_t|uint\d+_t)\s*\*?\s*\)"),
    # 14: Error return / cleanup jump
    re.compile(r"\breturn\s+(-\d+|-[A-Z_]+|NULL|nullptr|false|ERR[A-Z0-9_]*)\b|\bgoto\s+(err|error|out|fail|cleanup|exit)\w*\b"),
    # 15: Locking / concurrency primitives (race conditions)
    re.compile(r"\b(mutex|spin_lock|spin_unlock|pthread_mutex|rwlock|atomic_|lock|unlock)\w*\b"),
)


def get_node_feat_dim(
    use_semantic_features: bool = True,
    semantic_hash_dim: int = DEFAULT_HASH_DIM,
) -> int:
    if not use_semantic_features:
        return NODE_FEAT_DIM
    return NODE_FEAT_DIM + NUM_SECURITY_FLAGS + semantic_hash_dim


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _hash_tokens_into_row(text: str, out_slice: np.ndarray) -> None:
    """Deterministic signed feature hashing (Weinberger trick) + L2 normalization."""
    dim = out_slice.shape[0]
    if dim <= 0 or not text:
        return
    tokens = _TOKEN_RE.findall(text[:500])
    if not tokens:
        return
    for tok in tokens:
        # Lowercase only short keywords/APIs while keeping case signal for macros like NULL
        key = tok if tok.isupper() else tok.lower()
        digest = hashlib.blake2b(key.encode("utf-8"), digest_size=4).digest()
        h = int.from_bytes(digest, "little")
        bucket = h % dim
        sign = 1.0 if ((h >> 31) & 1) == 0 else -1.0
        out_slice[bucket] += sign

    norm = float(np.linalg.norm(out_slice))
    if norm > 1e-8:
        out_slice /= norm


def build_node_features_np(
    nodes: List[Dict[str, Any]],
    relative_line_num: bool = True,
    use_semantic_features: bool = True,
    semantic_hash_dim: int = DEFAULT_HASH_DIM,
) -> np.ndarray:
    """Build (N, 38) or (N, 118) float32 node feature matrix."""
    n = len(nodes)
    total_dim = get_node_feat_dim(use_semantic_features, semantic_hash_dim)
    x = np.zeros((n, total_dim), dtype=np.float32)

    min_line = 0.0
    line_span = 1.0
    if relative_line_num and n > 0:
        valid_lines = [
            _safe_float(nd.get("lineNumber"), -1.0)
            for nd in nodes
            if nd.get("lineNumber") is not None
        ]
        valid_lines = [ln for ln in valid_lines if ln > 0.0]
        if valid_lines:
            min_line = min(valid_lines)
            line_span = max(1.0, max(valid_lines) - min_line)

    for i, node in enumerate(nodes):
        # 1. 33-dim one-hot encoding of CPG node type (_label)
        label = str(node.get("_label") or "UNKNOWN")
        type_idx = NODE_TYPE_TO_IDX.get(label, _UNKNOWN_NODE_IDX)
        x[i, type_idx] = 1.0

        # 2. Normalized code snippet length
        raw_code = str(node.get("code") or "")
        if raw_code:
            norm_code = _WS_RE.sub(" ", raw_code).strip()
            code_len = min(len(norm_code), 500) / 500.0
        else:
            norm_code = ""
            code_len = 0.0

        # 3. Line number: function-relative [0, 1] or raw /5000
        raw_line = _safe_float(node.get("lineNumber"), 0.0)
        if relative_line_num:
            line_num = (
                min(max((raw_line - min_line) / line_span, 0.0), 1.0)
                if raw_line > 0.0
                else 0.0
            )
        else:
            line_num = min(max(raw_line, 0.0), 5000.0) / 5000.0

        # 4. Pointer type indicator
        type_full = str(node.get("typeFullName") or "")
        is_ptr = 1.0 if "*" in type_full else 0.0

        # 5. External function flag
        is_ext = 1.0 if bool(node.get("isExternal", False)) else 0.0

        # 6. Argument index
        arg_raw = _safe_float(node.get("argumentIndex"), 0.0)
        arg_idx = min(max(arg_raw, 0.0), 10.0) / 10.0

        x[i, NUM_NODE_TYPES + 0] = code_len
        x[i, NUM_NODE_TYPES + 1] = line_num
        x[i, NUM_NODE_TYPES + 2] = is_ptr
        x[i, NUM_NODE_TYPES + 3] = is_ext
        x[i, NUM_NODE_TYPES + 4] = arg_idx

        if use_semantic_features:
            method_full = str(node.get("methodFullName") or "")
            name_str = str(node.get("name") or "")
            sem_text = f"{method_full} {name_str} {norm_code} {type_full}".strip()

            # 16 explicit C/C++ security-domain flags
            sec_offset = NODE_FEAT_DIM
            if sem_text:
                for p_idx, pat in enumerate(_SEC_PATTERNS):
                    if pat.search(sem_text):
                        x[i, sec_offset + p_idx] = 1.0

                # 64-dim signed token hash over code + methodFullName + name
                hash_offset = sec_offset + NUM_SECURITY_FLAGS
                _hash_tokens_into_row(
                    f"{method_full} {name_str} {norm_code}",
                    x[i, hash_offset : hash_offset + semantic_hash_dim],
                )

    return x


def extract_graph_arrays(
    graph_obj: Dict[str, Any],
    allowed_edge_types: Optional[Set[str]] = None,
    add_reverse_edges: bool = True,
    relative_line_num: bool = True,
    use_semantic_features: bool = True,
    semantic_hash_dim: int = DEFAULT_HASH_DIM,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert a Joern MegaVul JSON graph into NumPy (x, edge_index, edge_attr)."""
    nodes = graph_obj.get("nodes") or []
    edges = graph_obj.get("edges") or []

    id_to_idx: Dict[Any, int] = {node.get("id"): i for i, node in enumerate(nodes)}
    x = build_node_features_np(
        nodes,
        relative_line_num=relative_line_num,
        use_semantic_features=use_semantic_features,
        semantic_hash_dim=semantic_hash_dim,
    )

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
    prepared_dir: Path | str,
    split: str,
    edge_filter: str = "all",
    add_reverse_edges: bool = True,
    use_cache: bool = True,
    relative_line_num: bool = True,
    use_semantic_features: bool = True,
    semantic_hash_dim: int = DEFAULT_HASH_DIM,
) -> List[Any]:
    """Load a prepared split into memory as PyG Data objects with .pt caching."""
    import torch
    from torch_geometric.data import Data

    prepared_dir = Path(prepared_dir)
    if edge_filter not in EDGE_ABLATION_PRESETS:
        raise ValueError(f"Unknown edge_filter {edge_filter!r}; choose from {sorted(EDGE_ABLATION_PRESETS)}")

    cache_dir = prepared_dir / "cache"
    rev_tag = "rev" if add_reverse_edges else "dir"
    line_tag = "relline" if relative_line_num else "absline"
    sem_tag = f"sem{semantic_hash_dim}" if use_semantic_features else "struct38"
    cache_file = cache_dir / f"{split}_{edge_filter}_{rev_tag}_{line_tag}_{sem_tag}.pt"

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
            raise ValueError("testing_imbalanced not found in manifest.")
    else:
        records = manifest["splits"][split]

    allowed_edges = EDGE_ABLATION_PRESETS[edge_filter]
    data_list: List[Data] = []

    for rec in tqdm(records, desc=f"Building PyG graphs ({split}, {sem_tag})", unit="graph"):
        gpath = prepared_dir / rec["path"]
        with gpath.open("r", encoding="utf-8") as fh:
            graph_obj = json.load(fh)

        x_np, ei_np, ea_np = extract_graph_arrays(
            graph_obj,
            allowed_edge_types=allowed_edges,
            add_reverse_edges=add_reverse_edges,
            relative_line_num=relative_line_num,
            use_semantic_features=use_semantic_features,
            semantic_hash_dim=semantic_hash_dim,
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
