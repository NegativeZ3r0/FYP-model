"""Configuration and vocabularies for FastVulnGNN on MegaVul.

Matches Section 3 and Table 1 of:
Elalfy et al., "Efficient Software Vulnerability Detection Using
Edge-Conditioned Graph Neural Networks on Heterogeneous Code Property Graphs"
(Information 2026, 17, 793).
"""

from dataclasses import dataclass, field
from typing import Dict, List, Set

# 33 Joern 2.0.x C/C++ CPG node types (Section 3.1, Figure 3, and SPECIFICATION.md)
# Index 32 ("UNKNOWN") captures any unseen or rare Joern node label.
NODE_TYPES: List[str] = [
    "METHOD",
    "IDENTIFIER",
    "CALL",
    "CONTROL_STRUCTURE",
    "LITERAL",
    "LOCAL",
    "RETURN",
    "BLOCK",
    "FIELD_IDENTIFIER",
    "METHOD_PARAMETER_IN",
    "METHOD_PARAMETER_OUT",
    "METHOD_RETURN",
    "TYPE_REF",
    "TYPE",
    "TYPE_DECL",
    "TYPE_ARGUMENT",
    "TYPE_PARAMETER",
    "BINDING",
    "COMMENT",
    "FILE",
    "JUMP_TARGET",
    "META_DATA",
    "NAMESPACE",
    "NAMESPACE_BLOCK",
    "MEMBER",
    "MODIFIER",
    "METHOD_REF",
    "CLOSURE_BINDING",
    "ANNOTATION",
    "ANNOTATION_LITERAL",
    "ANNOTATION_PARAMETER",
    "ANNOTATION_PARAMETER_ASSIGN",
    "UNKNOWN",
]

NODE_TYPE_TO_IDX: Dict[str, int] = {label: i for i, label in enumerate(NODE_TYPES)}
NUM_NODE_TYPES: int = len(NODE_TYPES)  # 33
NUM_NUMERIC_NODE_FEATS: int = 5
NODE_FEAT_DIM: int = NUM_NODE_TYPES + NUM_NUMERIC_NODE_FEATS  # 38

# 21 Joern CPG edge types (Section 3.1, page 6 of FastVulnGNN.pdf)
EDGE_TYPES: List[str] = [
    "AST",
    "CFG",
    "REACHING_DEF",
    "CALL",
    "DOMINATE",
    "POST_DOMINATE",
    "CONTAINS",
    "REF",
    "EVAL_TYPE",
    "ARGUMENT",
    "PARAMETER_LINK",
    "SOURCE_FILE",
    "BINDS",
    "RECEIVER",
    "CONDITION",
    "BINDS_TO",
    "INHERITS_FROM",
    "ALIAS_OF",
    "TAGGED_BY",
    "CAPTURE",
    "CDG",
]

EDGE_TYPE_TO_IDX: Dict[str, int] = {etype: i for i, etype in enumerate(EDGE_TYPES)}
NUM_EDGE_TYPES: int = len(EDGE_TYPES)  # 21

# Symmetric edge types for which reverse edges are added (Section 3.2)
SYMMETRIC_EDGE_TYPES: Set[str] = {
    "ALIAS_OF",
    "PARAMETER_LINK",
    "REF",
    "BINDS",
    "BINDS_TO",
}

# Edge-type ablation presets (Section 5.5, Table 6)
EDGE_ABLATION_PRESETS: Dict[str, Set[str]] = {
    "all": set(EDGE_TYPES),
    "ast": {"AST"},
    "cfg": {"CFG"},
    "dataflow": {"REACHING_DEF", "CDG"},
    "ast_cfg": {"AST", "CFG"},
    "ast_cfg_df": {"AST", "CFG", "REACHING_DEF", "CDG"},
}

# Coarse domain keyword heuristics for organization stratification (Section 4.1)
DOMAIN_KEYWORDS: Dict[str, List[str]] = {
    "os_kernel": [
        "linux", "kernel", "freebsd", "openbsd", "netbsd", "xen", "qemu",
        "kvm", "android", "systemd", "glibc", "musl", "u-boot", "zephyr",
        "torvalds", "illumos", "darwin", "xnu",
    ],
    "network_crypto": [
        "openssl", "mbedtls", "wolfssl", "gnutls", "libressl", "boringssl",
        "openssh", "curl", "wireshark", "tcpdump", "nginx", "httpd", "apache",
        "bind", "unbound", "haproxy", "squid", "strongswan", "openvpn",
        "libssh", "net-snmp", "frr", "suricata", "zeek", "ntp", "dnsmasq",
    ],
    "multimedia": [
        "ffmpeg", "libav", "imagemagick", "graphicsmagick", "gpac", "vlc",
        "videolan", "gstreamer", "libpng", "libjpeg", "libtiff", "libwebp",
        "openjpeg", "freetype", "harfbuzz", "cairo", "poppler", "mupdf",
        "ghostscript", "ghostpdl", "jasper", "exiv2", "libsndfile", "opus",
    ],
}


def classify_org_domain(org_name: str) -> str:
    """Assign an organization/repository name to one of 4 coarse domain categories."""
    lower = org_name.lower()
    for domain, keywords in DOMAIN_KEYWORDS.items():
        if any(kw in lower for kw in keywords):
            return domain
    return "application"


@dataclass
class PipelineConfig:
    """Hyperparameters and paths matching FastVulnGNN Table 1 & Section 4."""

    # Paths (relative to FYP-src/ by default)
    dataset_dir: str = "dataset"
    zip_filename: str = "megavul_graph.zip"
    json_filename: str = "megavul_simple.json"
    prepared_dir: str = "prepared_data"
    output_dir: str = "runs"

    # Dataset preparation (Section 3.2 & Section 4.1)
    num_orgs: int = 200          # 200 stratified orgs (set 0 to use all orgs)
    min_nodes: int = 3
    max_nodes: int = 2000
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    balance_classes: bool = True
    deduplicate_ast: bool = True
    add_reverse_edges: bool = True
    seed: int = 42

    # Model architecture (Table 1 & Listing 3)
    node_feat_dim: int = NODE_FEAT_DIM  # 38
    edge_feat_dim: int = NUM_EDGE_TYPES # 21
    hidden_dim: int = 64
    num_layers: int = 3
    dropout: float = 0.3

    # Optimization & regularization (Section 3.5 & Table 1)
    batch_size: int = 64
    lr: float = 0.002
    weight_decay: float = 1e-4
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    label_smoothing: float = 0.05
    t_0: int = 10
    t_mult: int = 2
    eta_min: float = 1e-6
    grad_clip_norm: float = 1.0
    max_epochs: int = 100
    early_stopping_patience: int = 15

    # CPU runtime tuning (Intel Core i5-12450H, 16 GB RAM, Arch Linux)
    num_threads: int = 4  # 4 P-cores on i5-12450H; set 1 for single-core benchmark
    edge_filter: str = "all"
    extra_tags: List[str] = field(default_factory=list)
