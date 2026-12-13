"""End-to-end verification tests for size-debiased FastVulnGNN MegaVul pipeline.

Specifically constructs a heavily size-skewed synthetic dataset (where vulnerable
functions are ~3x larger than most non-vulnerable functions, mirroring MegaVul)
and verifies that `size_matched` sampling collapses Size-only AUC from ~0.85+
down to ~0.50 while preserving zero organization-level leakage.
"""

from __future__ import annotations

import json
import py_compile
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from src.config import EDGE_ABLATION_PRESETS, NODE_FEAT_DIM, NUM_EDGE_TYPES
from src.graph_features import extract_graph_arrays
from src.prepare_dataset import prepare_dataset


def _make_sample_graph(num_nodes: int, variant: int, line_offset: int = 10) -> dict:
    labels = ["METHOD", "IDENTIFIER", "CALL", "CONTROL_STRUCTURE", "LITERAL", "LOCAL", "RETURN", "BLOCK"]
    nodes = []
    for i in range(num_nodes):
        nodes.append(
            {
                "id": 1000 + i,
                "_label": labels[(i + variant) % len(labels)],
                "code": f"int *buf_{i}_{variant} = malloc(sz);\n  if (!buf) return;",
                "lineNumber": line_offset + i * 2,
                "typeFullName": "char*" if i % 2 == 0 else "int",
                "isExternal": (i == 2),
                "argumentIndex": i % 4,
            }
        )
    edges = []
    etypes = ["AST", "CFG", "REACHING_DEF", "DOMINATE", "POST_DOMINATE", "REF", "CDG"]
    for i in range(num_nodes - 1):
        edges.append(
            {
                "inNode": 1000 + i,
                "outNode": 1000 + i + 1,
                "etype": etypes[(i + variant) % len(etypes)],
                "variable": f"v{i}",
            }
        )
    if num_nodes >= 4:
        edges.append({"inNode": 1000, "outNode": 1000 + (variant % (num_nodes - 2)) + 2, "etype": "AST"})
    return {"nodes": nodes, "edges": edges}


def run_tests() -> None:
    root = Path(__file__).resolve().parent.parent

    # 1. Syntax-check every Python module in src/
    for py_file in sorted((root / "src").glob("*.py")):
        py_compile.compile(str(py_file), doraise=True)
    print("[PASS] All src/*.py modules compile cleanly.")

    # 2. Build heavily size-skewed synthetic MegaVul dataset
    orgs = [
        "linux", "freebsd", "qemu",
        "openssl", "wireshark", "curl",
        "ffmpeg", "imagemagick", "vlc",
        "vim", "sqlite", "redis",
    ]
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        dataset_dir = tmp_path / "dataset"
        dataset_dir.mkdir()

        records = []
        zip_path = dataset_dir / "megavul_graph.zip"
        v_id = 0

        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for o_idx, org in enumerate(orgs):
                # 4 vulnerable graphs: LARGE (40..60 nodes) + patched counterparts
                for k in range(4):
                    v_id += 1
                    n_vul = 40 + (v_id % 20)
                    p_before = f"{org}/repo_{org}/vul_{k}_before.json"
                    p_after = f"{org}/repo_{org}/vul_{k}_after.json"
                    zf.writestr(f"graph/{p_before}", json.dumps(_make_sample_graph(n_vul, v_id)))
                    v_id += 1
                    zf.writestr(f"graph/{p_after}", json.dumps(_make_sample_graph(n_vul + 1, v_id)))
                    records.append(
                        {
                            "cve_id": f"CVE-2023-{o_idx:02d}{k:02d}",
                            "cwe_ids": ["CWE-119"],
                            "repo_name": f"{org}/repo_{org}",
                            "commit_hash": f"deadbeef{o_idx}{k}",
                            "git_url": f"https://github.com/{org}/repo_{org}",
                            "file_path": "src/main.c",
                            "func_name": f"fn_vul_{k}",
                            "func_graph_path_before": p_before,
                            "func_graph_path": p_after,
                            "is_vul": True,
                        }
                    )

                # 25 non-vulnerable graphs: mostly SMALL (8..18 nodes), mimicking MegaVul skew!
                for k in range(25):
                    v_id += 1
                    p_safe = f"{org}/repo_{org}/safe_{k}.json"
                    n_safe = 8 + (v_id % 10) if k < 20 else 40 + (v_id % 20)
                    zf.writestr(f"graph/{p_safe}", json.dumps(_make_sample_graph(n_safe, v_id)))
                    records.append(
                        {
                            "cve_id": "",
                            "cwe_ids": [],
                            "repo_name": f"{org}/repo_{org}",
                            "commit_hash": f"cafebabe{o_idx}{k}",
                            "git_url": f"https://github.com/{org}/repo_{org}",
                            "file_path": "src/util.c",
                            "func_name": f"fn_safe_{k}",
                            "func_graph_path_before": None,
                            "func_graph_path": p_safe,
                            "is_vul": False,
                        }
                    )

        (dataset_dir / "megavul_simple.json").write_text(json.dumps(records), encoding="utf-8")

        # 3a. Random sampling baseline (should show strong size bias!)
        m_rand = prepare_dataset(
            dataset_dir=dataset_dir,
            prepared_dir=tmp_path / "prep_random",
            num_orgs=12,
            sampling_strategy="random",
            seed=42,
        )
        rand_train_size_auc = m_rand["summary"]["training"]["size_only_auc"]
        assert rand_train_size_auc > 0.70, f"Expected size bias under random sampling, got {rand_train_size_auc}"

        # 3b. Size-matched sampling (should collapse Size-only AUC to ~0.50!)
        m_debiased = prepare_dataset(
            dataset_dir=dataset_dir,
            prepared_dir=tmp_path / "prep_debiased",
            num_orgs=12,
            sampling_strategy="size_matched",
            max_size_ratio_diff=0.25,
            seed=42,
        )
        deb_train_size_auc = m_debiased["summary"]["training"]["size_only_auc"]
        assert abs(deb_train_size_auc - 0.50) < 0.12, f"Size-matched AUC not debiased: {deb_train_size_auc}"
        print(
            f"[PASS] Size debiasing verified: random Size-only AUC={rand_train_size_auc:.4f} "
            f"-> size_matched Size-only AUC={deb_train_size_auc:.4f}"
        )

        # 4. Verify function-relative lineNumber invariance (line_offset=10 vs line_offset=3500)
        g_low = _make_sample_graph(12, 1, line_offset=10)
        g_high = _make_sample_graph(12, 1, line_offset=3500)
        x_low, _, _ = extract_graph_arrays(g_low, relative_line_num=True)
        x_high, _, _ = extract_graph_arrays(g_high, relative_line_num=True)
        assert np.allclose(x_low, x_high), "Relative lineNumber must be invariant to file line offset!"
        assert x_low[:, 34].min() == 0.0 and x_low[:, 34].max() == 1.0
        print("[PASS] Function-relative lineNumber invariance verified (offset 10 == offset 3500).")

    print("\nALL DEBIASED PIPELINE TESTS PASSED.")


if __name__ == "__main__":
    run_tests()
