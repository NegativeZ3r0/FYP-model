"""Step 1 (Run ONCE): Streaming, low-RAM selective extraction & stratification of MegaVul.

Never decompresses the entire megavul_graph.zip archive. Instead:
1. Indexes member paths from the zip central directory only.
2. Streams megavul_simple.json with O(1) RAM (discards heavy source/diff fields).
3. Stratifies organizations into 3 size bands x 4 coarse domains and samples
   `num_orgs` organizations (default 200, per FastVulnGNN Section 4.1).
4. Partitions organizations disjointly into training/ (70%), evaluation/ (15%),
   and testing/ (15%) to prevent cross-project and vul/patch data leakage.
5. Reads only candidate JSONs on-the-fly from the zip, filters by node count
   (3..2000), deduplicates by normalized AST structure hash, balances classes
   1:1 per split (retaining all valid vulnerable functions), and writes ONLY
   the selected graphs to:
       prepared_data/training/<org>/<sample_id>.json
       prepared_data/evaluation/<org>/<sample_id>.json
       prepared_data/testing/<org>/<sample_id>.json
       prepared_data/manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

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


def sanitize_dirname(name: str) -> str:
    """Make an organization name safe as a single directory name."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    return cleaned.strip("._") or "unknown_org"


def infer_org_name(
    rel_path: str,
    repo_name: Optional[str],
    git_url: Optional[str],
) -> str:
    """Extract the upstream organization / top-level project directory name."""
    # 1. Prefer top-level directory in the graph relative path if it has subdirectories
    norm = rel_path.replace("\\", "/").lstrip("/")
    parts = [p for p in norm.split("/") if p]
    if parts and parts[0].lower() in {"graph", "graphs", "megavul_graph", "cpg"}:
        parts = parts[1:]
    if len(parts) >= 2:
        return sanitize_dirname(parts[0])

    # 2. Fall back to git_url org (e.g., https://github.com/<org>/<repo>)
    if git_url:
        m = re.search(r"https?://[^/]+/([^/]+)/", git_url)
        if m:
            return sanitize_dirname(m.group(1))

    # 3. Fall back to repo_name
    if repo_name:
        first = repo_name.replace("\\", "/").split("/")[0]
        return sanitize_dirname(first)

    return "unknown_org"


def build_zip_index(zf: zipfile.ZipFile) -> Tuple[Dict[str, str], str]:
    """Index zip members without extracting anything.

    Returns:
        exact_map: normalized relative path -> exact zip member name
        common_prefix: detected top-level folder prefix (e.g. 'graph/' or '')
    """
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
            # Also register stripped keys for O(1) lookup against func_graph_path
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
    """Resolve a MegaVul func_graph_path(_before) string to a zip member name."""
    if not rel_path or not isinstance(rel_path, str):
        return None
    norm = rel_path.replace("\\", "/").lstrip("/")
    if norm in exact_map:
        return exact_map[norm]
    if common_prefix:
        prefixed = common_prefix + norm
        if prefixed in exact_map:
            return exact_map[prefixed]
    # Try stripping leading 'graph/' if JSON includes it but zip does not
    for lead in ("graph/", "graphs/", "megavul_graph/"):
        if norm.startswith(lead):
            trimmed = norm[len(lead):]
            if trimmed in exact_map:
                return exact_map[trimmed]
    return None


def compute_normalized_ast_hash(graph_obj: Dict[str, Any]) -> str:
    """Compute a structural hash of the normalized AST for near-duplicate removal.

    Uses node labels and AST parent->child label pairs so renaming variables or
    whitespace differences produce the same structural fingerprint (Section 4.1).
    """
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


def stratified_sample_orgs(
    org_to_candidates: Dict[str, List[CandidateGraph]],
    num_orgs: int,
    seed: int,
) -> List[str]:
    """Stratify organizations by 3 size bands x 4 coarse domains and sample proportionally."""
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

    # Distribute leftover slots by largest remainder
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
    """Assign each organization to exactly one split (training/evaluation/testing).

    Uses greedy target-proportion bin packing sorted by vulnerable count (with
    deterministic tie-breaking) so large projects like Linux do not collapse
    validation or test ratios, while guaranteeing zero org-level leakage.
    """
    rng = random.Random(seed)
    # Shuffle first for deterministic tie-breaking, then sort descending by vul count
    orgs = list(selected_orgs)
    rng.shuffle(orgs)
    orgs.sort(key=lambda o: org_vul_counts.get(o, 0), reverse=True)

    ratios = {
        "training": train_ratio,
        "evaluation": val_ratio,
        "testing": test_ratio,
    }
    total_vul = max(1, sum(org_vul_counts.get(o, 0) for o in orgs))
    targets = {split: ratios[split] * total_vul for split in ratios}
    current = {split: 0 for split in ratios}
    org_count = {split: 0 for split in ratios}

    assignment: Dict[str, str] = {}
    for org in orgs:
        v = org_vul_counts.get(org, 0)
        # Pick the split with the largest relative remaining capacity
        # (preferring empty splits first when org count >= 3)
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
    deduplicate_ast: bool = True,
    keep_natural_imbalance_test: bool = False,
    seed: int = 42,
    force: bool = False,
) -> Dict[str, Any]:
    """Run one-time selective zip extraction and organization-level stratification."""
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

            # Vulnerable function (before patch)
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
                        )
                    )

            # Non-vulnerable function (patched version if is_vul=True, or unchanged non-vul function)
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
                        )
                    )

        print(f"      Scanned {total_records:,} JSON entries -> {len(org_to_candidates):,} organizations with matched graphs.")

        if not org_to_candidates:
            raise RuntimeError(
                "No graph paths from megavul_simple.json matched entries in megavul_graph.zip. "
                "Check that func_graph_path values correspond to files inside megavul_graph.zip."
            )

        print(f"[3/5] Stratifying & sampling organizations (target num_orgs={num_orgs}, seed={seed})...")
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

        print("[4/5] Validating, AST-deduplicating, balancing, and selectively extracting graphs...")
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
            "filtered_node_count": 0,
            "filtered_ast_duplicates": 0,
            "filtered_corrupt_json": 0,
            "raw_valid_vul": 0,
            "raw_valid_nonvul": 0,
        }

        def validate_and_parse(cand: CandidateGraph) -> Optional[Tuple[bytes, int, int, str]]:
            """Read single member from zip without extracting archive, validate & hash."""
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

            return raw_bytes, n_nodes, len(edges), ast_hash

        def save_graph(split: str, cand: CandidateGraph, raw_bytes: bytes, n_nodes: int, n_edges: int) -> Dict[str, Any]:
            org_dir = prepared_dir / split / cand.org_name
            org_dir.mkdir(parents=True, exist_ok=True)
            base = Path(cand.zip_member).stem
            tag = "vul" if cand.label == 1 else "nonvul"
            short_hash = hashlib.md5(cand.zip_member.encode("utf-8")).hexdigest()[:8]
            out_name = f"{tag}_{base}_{short_hash}.json"
            out_path = org_dir / out_name
            out_path.write_bytes(raw_bytes)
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
            }

        # Group selected candidates by split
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
            # Step A: Keep ALL valid vulnerable functions in this split
            valid_vul_count = 0
            for cand in tqdm(split_vuls[split], desc=f"Extracting {split} (vul)", unit="graph"):
                res = validate_and_parse(cand)
                if res is None:
                    continue
                raw_bytes, n_nodes, n_edges, ast_hash = res
                if deduplicate_ast:
                    global_ast_hashes.add(ast_hash)
                rec_entry = save_graph(split, cand, raw_bytes, n_nodes, n_edges)
                manifest_splits[split].append(rec_entry)
                if split == "testing" and keep_natural_imbalance_test:
                    imbalanced_test_records.append(rec_entry)
                valid_vul_count += 1
                stats["raw_valid_vul"] += 1

            # Step B: Sample non-vulnerable functions without replacement
            nonvul_pool = list(split_nonvuls[split])
            rng.shuffle(nonvul_pool)

            need_imbalanced = (split == "testing" and keep_natural_imbalance_test)
            target_nonvul = valid_vul_count if balance_classes else len(nonvul_pool)
            valid_nonvul_count = 0

            pbar = tqdm(nonvul_pool, desc=f"Extracting {split} (non-vul)", unit="graph")
            for cand in pbar:
                if balance_classes and not need_imbalanced and valid_nonvul_count >= target_nonvul:
                    break
                res = validate_and_parse(cand)
                if res is None:
                    continue
                raw_bytes, n_nodes, n_edges, ast_hash = res
                if deduplicate_ast:
                    global_ast_hashes.add(ast_hash)
                stats["raw_valid_nonvul"] += 1

                if valid_nonvul_count < target_nonvul:
                    rec_entry = save_graph(split, cand, raw_bytes, n_nodes, n_edges)
                    manifest_splits[split].append(rec_entry)
                    if need_imbalanced:
                        imbalanced_test_records.append(rec_entry)
                    valid_nonvul_count += 1
                elif need_imbalanced:
                    # Store extra non-vul test graphs in testing_imbalanced/ for Section 5.10 eval
                    rec_entry = save_graph("testing_imbalanced", cand, raw_bytes, n_nodes, n_edges)
                    imbalanced_test_records.append(rec_entry)

            rng.shuffle(manifest_splits[split])

    print("[5/5] Writing manifest.json...")
    split_summary = {}
    for split in ("training", "evaluation", "testing"):
        items = manifest_splits[split]
        n_vul = sum(1 for x in items if x["label"] == 1)
        n_nonvul = sum(1 for x in items if x["label"] == 0)
        orgs_in_split = sorted({x["org"] for x in items})
        split_summary[split] = {
            "total": len(items),
            "vulnerable": n_vul,
            "non_vulnerable": n_nonvul,
            "num_orgs": len(orgs_in_split),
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
            f"(vul={s['vulnerable']}, non-vul={s['non_vulnerable']}, orgs={s['num_orgs']})"
        )
    print(f"  Saved to: {prepared_dir.resolve()}")
    return manifest


def parse_args() -> argparse.Namespace:
    cfg = PipelineConfig()
    parser = argparse.ArgumentParser(
        description="Selective zip extraction & org-stratified split for FastVulnGNN on MegaVul."
    )
    parser.add_argument("--dataset-dir", type=Path, default=Path(cfg.dataset_dir))
    parser.add_argument("--prepared-dir", type=Path, default=Path(cfg.prepared_dir))
    parser.add_argument("--zip-filename", type=str, default=cfg.zip_filename)
    parser.add_argument("--json-filename", type=str, default=cfg.json_filename)
    parser.add_argument("--num-orgs", type=int, default=cfg.num_orgs, help="200 per paper; 0 for all orgs")
    parser.add_argument("--min-nodes", type=int, default=cfg.min_nodes)
    parser.add_argument("--max-nodes", type=int, default=cfg.max_nodes)
    parser.add_argument("--no-balance", action="store_true", help="Disable 1:1 down-sampling")
    parser.add_argument("--no-dedup", action="store_true", help="Disable AST hash deduplication")
    parser.add_argument(
        "--keep-natural-imbalance-test",
        action="store_true",
        help="Also save natural-ratio test set for PR-AUC evaluation (Paper Section 5.10)",
    )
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
        deduplicate_ast=not args.no_dedup,
        keep_natural_imbalance_test=args.keep_natural_imbalance_test,
        seed=args.seed,
        force=args.force,
    )


if __name__ == "__main__":
    main()
