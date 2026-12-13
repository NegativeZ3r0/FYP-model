"""Step 1 (Run ONCE): Streaming, low-RAM selective extraction & size-matched stratification of MegaVul.

Never decompresses the entire megavul_graph.zip archive. Supports three negative
sampling strategies:
  - `size_matched` (default): matches each vulnerable graph 1-to-1 with a
    non-vulnerable graph of nearly identical node count (eliminates the
    MegaVul graph-size shortcut where num_nodes alone gets ~0.80 AUC).
  - `paired`: prioritizes each vulnerable function's patched counterpart
    (same commit/function, nearly identical node count) and fills any remainder
    with size-matched non-vulnerable graphs.
  - `random`: original FastVulnGNN paper random down-sampling (for ablation).
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import random
import re
import shutil
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from tqdm import tqdm

from .config import PipelineConfig, classify_org_domain
from .streaming_json import iter_megavul_metadata


@dataclass
class CandidateGraph:
    zip_member: str
    rel_path: str
    org_name: str
    repo_name: str
    label: int  # 1 = vulnerable, 0 = non-vulnerable
    cve_id: str
    cwe_ids: List[str]
    func_name: str
    commit_hash: str
    is_patched_pair: bool = False
    pair_key: str = ""


def sanitize_dirname(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    return cleaned.strip("._") or "unknown_org"


def infer_org_name(
    rel_path: str,
    repo_name: Optional[str],
    git_url: Optional[str],
) -> str:
    norm = rel_path.replace("\\", "/").lstrip("/")
    parts = [p for p in norm.split("/") if p]
    if parts and parts[0].lower() in {"graph", "graphs", "megavul_graph", "cpg"}:
        parts = parts[1:]
    if len(parts) >= 2:
        return sanitize_dirname(parts[0])

    if git_url:
        m = re.search(r"https?://[^/]+/([^/]+)/", git_url)
        if m:
            return sanitize_dirname(m.group(1))

    if repo_name:
        first = repo_name.replace("\\", "/").split("/")[0]
        return sanitize_dirname(first)

    return "unknown_org"


def build_zip_index(zf: zipfile.ZipFile) -> Tuple[Dict[str, str], str]:
    names = [n for n in zf.namelist() if not n.endswith("/") and n.endswith(".json")]
    exact_map: Dict[str, str] = {}
    prefix_counts: Dict[str, int] = defaultdict(int)

    for member in names:
        norm = member.replace("\\", "/").lstrip("/")
        exact_map[norm] = member
        parts = norm.split("/")
        if len(parts) > 1:
            prefix_counts[parts[0] + "/"] += 1

    common_prefix = ""
    if prefix_counts and names:
        top_prefix, count = max(prefix_counts.items(), key=lambda kv: kv[1])
        if count >= 0.8 * len(names) and top_prefix.rstrip("/").lower() in {
            "graph", "graphs", "megavul_graph", "cpg", "dataset",
        }:
            common_prefix = top_prefix
            for member in names:
                norm = member.replace("\\", "/").lstrip("/")
                if norm.startswith(common_prefix):
                    stripped = norm[len(common_prefix):]
                    exact_map.setdefault(stripped, member)

    return exact_map, common_prefix


def resolve_zip_member(
    rel_path: Optional[str],
    exact_map: Dict[str, str],
    common_prefix: str,
) -> Optional[str]:
    if not rel_path or not isinstance(rel_path, str):
        return None
    norm = rel_path.replace("\\", "/").lstrip("/")
    if norm in exact_map:
        return exact_map[norm]
    if common_prefix:
        prefixed = common_prefix + norm
        if prefixed in exact_map:
            return exact_map[prefixed]
    for lead in ("graph/", "graphs/", "megavul_graph/"):
        if norm.startswith(lead):
            trimmed = norm[len(lead):]
            if trimmed in exact_map:
                return exact_map[trimmed]
    return None


def compute_normalized_ast_hash(graph_obj: Dict[str, Any]) -> str:
    nodes = graph_obj.get("nodes") or []
    edges = graph_obj.get("edges") or []

    id_to_label: Dict[Any, str] = {}
    label_counts: Dict[str, int] = defaultdict(int)
    for node in nodes:
        nid = node.get("id")
        label = str(node.get("_label") or "UNKNOWN")
        id_to_label[nid] = label
        label_counts[label] += 1

    ast_pairs: List[str] = []
    for edge in edges:
        if edge.get("etype") == "AST":
            src_lbl = id_to_label.get(edge.get("inNode"), "UNK")
            dst_lbl = id_to_label.get(edge.get("outNode"), "UNK")
            ast_pairs.append(f"{src_lbl}>{dst_lbl}")
    ast_pairs.sort()

    sig = (
        "|".join(f"{k}:{v}" for k, v in sorted(label_counts.items()))
        + "||"
        + ",".join(ast_pairs)
    )
    return hashlib.sha1(sig.encode("utf-8")).hexdigest()


def _roc_auc_binary(labels: List[int], scores: List[float]) -> float:
    """Dependency-free exact ROC-AUC (Mann-Whitney U) for reporting size bias."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Rank-based exact AUC handling ties
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    i = 0
    n = len(s)
    while i < n:
        j = i
        while j + 1 < n and s[order[j + 1]] == s[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos_ranks = ranks[y == 1].sum()
    n_pos = len(pos)
    n_neg = len(neg)
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def stratified_sample_orgs(
    org_to_candidates: Dict[str, List[CandidateGraph]],
    num_orgs: int,
    seed: int,
) -> List[str]:
    all_orgs = sorted(org_to_candidates.keys())
    if num_orgs <= 0 or num_orgs >= len(all_orgs):
        return all_orgs

    rng = random.Random(seed)
    counts = sorted(len(org_to_candidates[o]) for o in all_orgs)
    q1 = counts[len(counts) // 3]
    q2 = counts[(2 * len(counts)) // 3]

    strata: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for org in all_orgs:
        n = len(org_to_candidates[org])
        size_band = "small" if n <= q1 else ("medium" if n <= q2 else "large")
        domain = classify_org_domain(org)
        strata[(size_band, domain)].append(org)

    total = len(all_orgs)
    selected: List[str] = []
    remainders: List[Tuple[float, Tuple[str, str]]] = []
    alloc: Dict[Tuple[str, str], int] = {}

    for key, orgs in strata.items():
        exact = num_orgs * (len(orgs) / total)
        base = min(len(orgs), int(exact))
        alloc[key] = base
        remainders.append((exact - base, key))

    deficit = num_orgs - sum(alloc.values())
    remainders.sort(key=lambda x: (-x[0], x[1]))
    for _, key in remainders:
        if deficit <= 0:
            break
        if alloc[key] < len(strata[key]):
            alloc[key] += 1
            deficit -= 1

    for key in sorted(strata.keys()):
        orgs = list(strata[key])
        rng.shuffle(orgs)
        selected.extend(orgs[: alloc[key]])

    return sorted(selected)


def partition_orgs_disjoint(
    selected_orgs: List[str],
    org_vul_counts: Dict[str, int],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Dict[str, str]:
    rng = random.Random(seed)
    orgs = list(selected_orgs)
    rng.shuffle(orgs)
    orgs.sort(key=lambda o: org_vul_counts.get(o, 0), reverse=True)

    ratios = {"training": train_ratio, "evaluation": val_ratio, "testing": test_ratio}
    total_vul = max(1, sum(org_vul_counts.get(o, 0) for o in orgs))
    targets = {split: ratios[split] * total_vul for split in ratios}
    current = {split: 0 for split in ratios}
    org_count = {split: 0 for split in ratios}

    assignment: Dict[str, str] = {}
    for org in orgs:
        v = org_vul_counts.get(org, 0)
        best_split = max(
            ratios.keys(),
            key=lambda s: (
                1 if (org_count[s] == 0 and len(orgs) >= 3) else 0,
                (targets[s] - current[s]) / max(1.0, targets[s]),
            ),
        )
        assignment[org] = best_split
        current[best_split] += v
        org_count[best_split] += 1

    return assignment


def select_size_matched_negatives(
    vul_entries: List[Tuple[CandidateGraph, int, int]],
    nonvul_pool: List[Tuple[CandidateGraph, int, int]],
    strategy: str,
    max_size_ratio_diff: float,
    rng: random.Random,
) -> Tuple[List[Tuple[CandidateGraph, int, int]], List[Tuple[CandidateGraph, int, int]]]:
    """Match vulnerable graphs 1-to-1 with same-size non-vulnerable graphs.

    Returns (kept_vuls, matched_nonvuls). Any vulnerable graph that cannot find
    a non-vulnerable match within `max_size_ratio_diff` (when strictly matching)
    is dropped only if `max_size_ratio_diff > 0` so Size-only AUC stays ~0.50.
    """
    if not vul_entries or not nonvul_pool:
        return [], []

    kept_vuls: List[Tuple[CandidateGraph, int, int]] = []
    matched_nonvuls: List[Tuple[CandidateGraph, int, int]] = []
    used_nonvul_idx: Set[int] = set()

    # Optional Pass 1: exact patched-pair matching (same commit + function)
    remaining_vuls: List[Tuple[CandidateGraph, int, int]] = []
    if strategy == "paired":
        pair_map: Dict[str, int] = {}
        for idx, (cand, _, _) in enumerate(nonvul_pool):
            if cand.is_patched_pair and cand.pair_key and cand.pair_key not in pair_map:
                pair_map[cand.pair_key] = idx
        for v_item in vul_entries:
            vcand, vn, _ = v_item
            match_i = pair_map.get(vcand.pair_key)
            if match_i is not None and match_i not in used_nonvul_idx:
                used_nonvul_idx.add(match_i)
                kept_vuls.append(v_item)
                matched_nonvuls.append(nonvul_pool[match_i])
            else:
                remaining_vuls.append(v_item)
    else:
        remaining_vuls = list(vul_entries)

    # Pass 2: nearest-neighbor size matching on remaining vulnerable graphs
    # Build sorted list of available (n_nodes, tie_break, orig_idx)
    avail = [
        (nonvul_pool[i][1], rng.random(), i)
        for i in range(len(nonvul_pool))
        if i not in used_nonvul_idx
    ]
    avail.sort(key=lambda t: (t[0], t[1]))
    avail_sizes = [t[0] for t in avail]
    alive = [True] * len(avail)

    # Process remaining vuls in random order to avoid systematic bias
    rng.shuffle(remaining_vuls)
    for v_item in remaining_vuls:
        _, vn, _ = v_item
        if not avail:
            break
        pos = bisect.bisect_left(avail_sizes, vn)

        # Search outward from `pos` for the closest unused non-vul graph
        left = pos - 1
        right = pos
        best_slot: Optional[int] = None
        best_diff = float("inf")

        # Limit scan window slightly for speed while guaranteeing closest alive match
        while left >= 0 or right < len(avail):
            cand_left = None
            while left >= 0 and not alive[left]:
                left -= 1
            if left >= 0:
                cand_left = abs(avail_sizes[left] - vn)

            cand_right = None
            while right < len(avail) and not alive[right]:
                right += 1
            if right < len(avail):
                cand_right = abs(avail_sizes[right] - vn)

            if cand_left is None and cand_right is None:
                break
            if cand_right is None or (cand_left is not None and cand_left <= cand_right):
                best_slot = left
                best_diff = cand_left  # type: ignore[assignment]
            else:
                best_slot = right
                best_diff = cand_right
            break

        if best_slot is None:
            break

        tol = max(10.0, max_size_ratio_diff * vn) if max_size_ratio_diff > 0 else float("inf")
        if best_diff <= tol:
            alive[best_slot] = False
            orig_idx = avail[best_slot][2]
            used_nonvul_idx.add(orig_idx)
            kept_vuls.append(v_item)
            matched_nonvuls.append(nonvul_pool[orig_idx])

    return kept_vuls, matched_nonvuls


def prepare_dataset(
    dataset_dir: Path,
    prepared_dir: Path,
    zip_filename: str = "megavul_graph.zip",
    json_filename: str = "megavul_simple.json",
    num_orgs: int = 200,
    min_nodes: int = 3,
    max_nodes: int = 2000,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    balance_classes: bool = True,
    sampling_strategy: str = "size_matched",
    max_size_ratio_diff: float = 0.25,
    deduplicate_ast: bool = True,
    keep_natural_imbalance_test: bool = False,
    seed: int = 42,
    force: bool = False,
) -> Dict[str, Any]:
    """Run one-time selective zip extraction and organization-level stratification."""
    if sampling_strategy not in {"size_matched", "paired", "random"}:
        raise ValueError(f"Invalid sampling_strategy={sampling_strategy!r}")

    manifest_path = prepared_dir / "manifest.json"
    if manifest_path.is_file() and not force:
        print(f"[prepare_dataset] Found existing {manifest_path}. Skipping preparation (use --force to rebuild).")
        with manifest_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    zip_path = dataset_dir / zip_filename
    json_path = dataset_dir / json_filename
    if not zip_path.is_file():
        raise FileNotFoundError(f"Graph zip archive not found: {zip_path}")
    if not json_path.is_file():
        raise FileNotFoundError(f"Metadata JSON not found: {json_path}")

    if force and prepared_dir.exists():
        shutil.rmtree(prepared_dir)
    for split in ("training", "evaluation", "testing"):
        (prepared_dir / split).mkdir(parents=True, exist_ok=True)

    print(f"[1/5] Indexing zip central directory (no decompression): {zip_path}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        exact_map, common_prefix = build_zip_index(zf)
        print(f"      Indexed {len(exact_map):,} JSON paths (detected prefix: {common_prefix!r})")

        print(f"[2/5] Streaming metadata from {json_path} (low-RAM mode)...")
        org_to_candidates: Dict[str, List[CandidateGraph]] = defaultdict(list)
        seen_members: Set[str] = set()
        total_records = 0

        for rec in tqdm(iter_megavul_metadata(json_path), desc="Scanning megavul_simple.json", unit="fn"):
            total_records += 1
            is_vul = bool(rec.get("is_vul"))
            repo_name = str(rec.get("repo_name") or "")
            git_url = rec.get("git_url")
            cve_id = str(rec.get("cve_id") or "")
            cwe_ids = list(rec.get("cwe_ids") or [])
            func_name = str(rec.get("func_name") or "")
            commit_hash = str(rec.get("commit_hash") or "")
            pair_key = f"{repo_name}|{commit_hash}|{rec.get('file_path') or ''}|{func_name}"

            if is_vul and rec.get("func_graph_path_before"):
                rel_before = str(rec["func_graph_path_before"])
                member = resolve_zip_member(rel_before, exact_map, common_prefix)
                if member and member not in seen_members:
                    seen_members.add(member)
                    org = infer_org_name(rel_before, repo_name, git_url)
                    org_to_candidates[org].append(
                        CandidateGraph(
                            zip_member=member,
                            rel_path=rel_before,
                            org_name=org,
                            repo_name=repo_name,
                            label=1,
                            cve_id=cve_id,
                            cwe_ids=cwe_ids,
                            func_name=func_name,
                            commit_hash=commit_hash,
                            pair_key=pair_key,
                        )
                    )

            if rec.get("func_graph_path"):
                rel_after = str(rec["func_graph_path"])
                member = resolve_zip_member(rel_after, exact_map, common_prefix)
                if member and member not in seen_members:
                    seen_members.add(member)
                    org = infer_org_name(rel_after, repo_name, git_url)
                    org_to_candidates[org].append(
                        CandidateGraph(
                            zip_member=member,
                            rel_path=rel_after,
                            org_name=org,
                            repo_name=repo_name,
                            label=0,
                            cve_id=cve_id,
                            cwe_ids=cwe_ids,
                            func_name=func_name,
                            commit_hash=commit_hash,
                            is_patched_pair=is_vul,
                            pair_key=pair_key if is_vul else "",
                        )
                    )

        print(f"      Scanned {total_records:,} JSON entries -> {len(org_to_candidates):,} organizations with matched graphs.")
        if not org_to_candidates:
            raise RuntimeError("No graph paths from megavul_simple.json matched entries in megavul_graph.zip.")

        print(f"[3/5] Stratifying & sampling organizations (target num_orgs={num_orgs}, strategy={sampling_strategy}, seed={seed})...")
        selected_orgs = stratified_sample_orgs(org_to_candidates, num_orgs=num_orgs, seed=seed)
        org_vul_counts = {
            org: sum(1 for c in org_to_candidates[org] if c.label == 1)
            for org in selected_orgs
        }
        org_to_split = partition_orgs_disjoint(
            selected_orgs=selected_orgs,
            org_vul_counts=org_vul_counts,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
        )

        print("[4/5] Validating, AST-deduplicating, size-matching, and selectively extracting graphs...")
        rng = random.Random(seed)
        global_ast_hashes: Set[str] = set()
        manifest_splits: Dict[str, List[Dict[str, Any]]] = {
            "training": [],
            "evaluation": [],
            "testing": [],
        }
        imbalanced_test_records: List[Dict[str, Any]] = []

        stats = {
            "total_orgs_available": len(org_to_candidates),
            "selected_orgs_count": len(selected_orgs),
            "sampling_strategy": sampling_strategy,
            "filtered_node_count": 0,
            "filtered_ast_duplicates": 0,
            "filtered_corrupt_json": 0,
            "raw_valid_vul": 0,
            "raw_valid_nonvul": 0,
        }

        def validate_and_measure(cand: CandidateGraph) -> Optional[Tuple[int, int, str]]:
            """Read member from zip, validate node count & AST dedup, return (n_nodes, n_edges, ast_hash) without retaining raw bytes."""
            try:
                raw_bytes = zf.read(cand.zip_member)
                graph_obj = json.loads(raw_bytes)
            except Exception:
                stats["filtered_corrupt_json"] += 1
                return None

            nodes = graph_obj.get("nodes") or []
            edges = graph_obj.get("edges") or []
            n_nodes = len(nodes)
            if n_nodes < min_nodes or n_nodes > max_nodes:
                stats["filtered_node_count"] += 1
                return None

            ast_hash = compute_normalized_ast_hash(graph_obj) if deduplicate_ast else ""
            if deduplicate_ast and ast_hash in global_ast_hashes:
                stats["filtered_ast_duplicates"] += 1
                return None

            return n_nodes, len(edges), ast_hash

        def extract_and_save(split: str, cand: CandidateGraph, n_nodes: int, n_edges: int) -> Dict[str, Any]:
            org_dir = prepared_dir / split / cand.org_name
            org_dir.mkdir(parents=True, exist_ok=True)
            base = Path(cand.zip_member).stem
            tag = "vul" if cand.label == 1 else "nonvul"
            short_hash = hashlib.md5(cand.zip_member.encode("utf-8")).hexdigest()[:8]
            out_name = f"{tag}_{base}_{short_hash}.json"
            out_path = org_dir / out_name
            out_path.write_bytes(zf.read(cand.zip_member))
            return {
                "path": str(out_path.relative_to(prepared_dir)).replace("\\", "/"),
                "org": cand.org_name,
                "repo": cand.repo_name,
                "label": cand.label,
                "num_nodes": n_nodes,
                "num_edges": n_edges,
                "cve_id": cand.cve_id,
                "cwe_ids": cand.cwe_ids,
                "func_name": cand.func_name,
                "commit_hash": cand.commit_hash,
                "is_patched_pair": cand.is_patched_pair,
            }

        split_vuls: Dict[str, List[CandidateGraph]] = defaultdict(list)
        split_nonvuls: Dict[str, List[CandidateGraph]] = defaultdict(list)
        for org in selected_orgs:
            split = org_to_split[org]
            for cand in org_to_candidates[org]:
                if cand.label == 1:
                    split_vuls[split].append(cand)
                else:
                    split_nonvuls[split].append(cand)

        for split in ("training", "evaluation", "testing"):
            # Step A: Measure all valid vulnerable graphs in this split
            valid_vuls: List[Tuple[CandidateGraph, int, int]] = []
            for cand in tqdm(split_vuls[split], desc=f"Scanning {split} (vul)", unit="graph"):
                res = validate_and_measure(cand)
                if res is None:
                    continue
                n_nodes, n_edges, ast_hash = res
                if deduplicate_ast:
                    global_ast_hashes.add(ast_hash)
                valid_vuls.append((cand, n_nodes, n_edges))
                stats["raw_valid_vul"] += 1

            # Step B: Measure non-vulnerable pool
            nonvul_pool_cands = list(split_nonvuls[split])
            rng.shuffle(nonvul_pool_cands)

            if not balance_classes or sampling_strategy == "random":
                # Stream-stop early when random 1:1 balancing
                need_imbalanced = (split == "testing" and keep_natural_imbalance_test)
                target_nonvul = len(valid_vuls) if balance_classes else len(nonvul_pool_cands)

                for cand, n_nodes, n_edges in valid_vuls:
                    rec_entry = extract_and_save(split, cand, n_nodes, n_edges)
                    manifest_splits[split].append(rec_entry)
                    if need_imbalanced:
                        imbalanced_test_records.append(rec_entry)

                saved_nonvul = 0
                for cand in tqdm(nonvul_pool_cands, desc=f"Extracting {split} (non-vul)", unit="graph"):
                    if balance_classes and not need_imbalanced and saved_nonvul >= target_nonvul:
                        break
                    res = validate_and_measure(cand)
                    if res is None:
                        continue
                    n_nodes, n_edges, ast_hash = res
                    if deduplicate_ast:
                        global_ast_hashes.add(ast_hash)
                    stats["raw_valid_nonvul"] += 1
                    if saved_nonvul < target_nonvul:
                        rec_entry = extract_and_save(split, cand, n_nodes, n_edges)
                        manifest_splits[split].append(rec_entry)
                        if need_imbalanced:
                            imbalanced_test_records.append(rec_entry)
                        saved_nonvul += 1
                    elif need_imbalanced:
                        rec_entry = extract_and_save("testing_imbalanced", cand, n_nodes, n_edges)
                        imbalanced_test_records.append(rec_entry)
            else:
                # Size-matched or paired: scan non-vul sizes (metadata-only, tiny RAM), then extract matches
                valid_nonvuls: List[Tuple[CandidateGraph, int, int]] = []
                for cand in tqdm(nonvul_pool_cands, desc=f"Indexing sizes {split} (non-vul)", unit="graph"):
                    res = validate_and_measure(cand)
                    if res is None:
                        continue
                    n_nodes, n_edges, ast_hash = res
                    if deduplicate_ast:
                        global_ast_hashes.add(ast_hash)
                    valid_nonvuls.append((cand, n_nodes, n_edges))
                    stats["raw_valid_nonvul"] += 1

                kept_vuls, matched_nonvuls = select_size_matched_negatives(
                    vul_entries=valid_vuls,
                    nonvul_pool=valid_nonvuls,
                    strategy=sampling_strategy,
                    max_size_ratio_diff=max_size_ratio_diff,
                    rng=rng,
                )
                matched_members = {c.zip_member for c, _, _ in matched_nonvuls}

                for cand, n_nodes, n_edges in tqdm(kept_vuls + matched_nonvuls, desc=f"Extracting {split} (matched)", unit="graph"):
                    rec_entry = extract_and_save(split, cand, n_nodes, n_edges)
                    manifest_splits[split].append(rec_entry)
                    if split == "testing" and keep_natural_imbalance_test:
                        imbalanced_test_records.append(rec_entry)

                if split == "testing" and keep_natural_imbalance_test:
                    for cand, n_nodes, n_edges in valid_nonvuls:
                        if cand.zip_member not in matched_members:
                            rec_entry = extract_and_save("testing_imbalanced", cand, n_nodes, n_edges)
                            imbalanced_test_records.append(rec_entry)

            rng.shuffle(manifest_splits[split])

    print("[5/5] Writing manifest.json...")
    split_summary = {}
    for split in ("training", "evaluation", "testing"):
        items = manifest_splits[split]
        n_vul = sum(1 for x in items if x["label"] == 1)
        n_nonvul = sum(1 for x in items if x["label"] == 0)
        orgs_in_split = sorted({x["org"] for x in items})
        size_auc = _roc_auc_binary(
            [x["label"] for x in items],
            [float(x["num_nodes"]) for x in items],
        )
        vul_mean_n = float(np.mean([x["num_nodes"] for x in items if x["label"] == 1])) if n_vul else 0.0
        safe_mean_n = float(np.mean([x["num_nodes"] for x in items if x["label"] == 0])) if n_nonvul else 0.0
        split_summary[split] = {
            "total": len(items),
            "vulnerable": n_vul,
            "non_vulnerable": n_nonvul,
            "num_orgs": len(orgs_in_split),
            "vul_mean_nodes": round(vul_mean_n, 1),
            "safe_mean_nodes": round(safe_mean_n, 1),
            "size_only_auc": round(size_auc, 4),
            "orgs": orgs_in_split,
        }

    manifest: Dict[str, Any] = {
        "config": {
            "num_orgs": num_orgs,
            "min_nodes": min_nodes,
            "max_nodes": max_nodes,
            "train_ratio": train_ratio,
            "val_ratio": val_ratio,
            "test_ratio": test_ratio,
            "balance_classes": balance_classes,
            "sampling_strategy": sampling_strategy,
            "max_size_ratio_diff": max_size_ratio_diff,
            "deduplicate_ast": deduplicate_ast,
            "seed": seed,
        },
        "stats": stats,
        "summary": split_summary,
        "splits": manifest_splits,
    }
    if keep_natural_imbalance_test:
        manifest["testing_imbalanced"] = imbalanced_test_records

    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    print("\n=== Dataset Preparation Complete ===")
    for split in ("training", "evaluation", "testing"):
        s = split_summary[split]
        print(
            f"  {split:10s}: {s['total']:4d} graphs "
            f"(vul={s['vulnerable']}, non-vul={s['non_vulnerable']}, orgs={s['num_orgs']}) | "
            f"mean_nodes vul={s['vul_mean_nodes']:.1f} vs safe={s['safe_mean_nodes']:.1f} | "
            f"Size-only AUC={s['size_only_auc']:.4f}"
        )
    print(f"  Saved to: {prepared_dir.resolve()}")
    return manifest


def parse_args() -> argparse.Namespace:
    cfg = PipelineConfig()
    parser = argparse.ArgumentParser(
        description="Selective zip extraction & size-matched org-stratified split for FastVulnGNN."
    )
    parser.add_argument("--dataset-dir", type=Path, default=Path(cfg.dataset_dir))
    parser.add_argument("--prepared-dir", type=Path, default=Path(cfg.prepared_dir))
    parser.add_argument("--zip-filename", type=str, default=cfg.zip_filename)
    parser.add_argument("--json-filename", type=str, default=cfg.json_filename)
    parser.add_argument("--num-orgs", type=int, default=cfg.num_orgs, help="200 per paper; 0 for all orgs")
    parser.add_argument("--min-nodes", type=int, default=cfg.min_nodes)
    parser.add_argument("--max-nodes", type=int, default=cfg.max_nodes)
    parser.add_argument(
        "--sampling-strategy",
        type=str,
        default="size_matched",
        choices=["size_matched", "paired", "random"],
        help="size_matched (debiased default), paired (prefer vul+patch pairs), or random (paper baseline)",
    )
    parser.add_argument(
        "--max-size-ratio-diff",
        type=float,
        default=0.25,
        help="Max relative node-count gap allowed for size matching (0.25 = +-25%%; 0 = unlimited nearest)",
    )
    parser.add_argument("--no-balance", action="store_true", help="Disable 1:1 down-sampling")
    parser.add_argument("--no-dedup", action="store_true", help="Disable AST hash deduplication")
    parser.add_argument("--keep-natural-imbalance-test", action="store_true")
    parser.add_argument("--seed", type=int, default=cfg.seed)
    parser.add_argument("--force", action="store_true", help="Overwrite existing prepared_data/")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prepare_dataset(
        dataset_dir=args.dataset_dir,
        prepared_dir=args.prepared_dir,
        zip_filename=args.zip_filename,
        json_filename=args.json_filename,
        num_orgs=args.num_orgs,
        min_nodes=args.min_nodes,
        max_nodes=args.max_nodes,
        balance_classes=not args.no_balance,
        sampling_strategy=args.sampling_strategy,
        max_size_ratio_diff=args.max_size_ratio_diff,
        deduplicate_ast=not args.no_dedup,
        keep_natural_imbalance_test=args.keep_natural_imbalance_test,
        seed=args.seed,
        force=args.force,
    )


if __name__ == "__main__":
    main()
