"""Memory-efficient streaming parser for megavul_simple.json.

On a 16 GB RAM machine, loading megavul_simple.json in full via json.load()
can consume 8-12+ GB because each entry contains full C/C++ source strings,
abstracted code, and diffs. This module streams top-level JSON objects one at a
time (using `ijson` if installed, or a zero-dependency incremental JSONDecoder
fallback) and retains only the lightweight metadata fields needed for
stratification and selective zip extraction.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterator

try:
    import ijson  # type: ignore
    HAS_IJSON = True
except ImportError:
    HAS_IJSON = False


KEEP_FIELDS = (
    "cve_id",
    "cwe_ids",
    "repo_name",
    "commit_hash",
    "git_url",
    "file_path",
    "func_name",
    "func_graph_path",
    "func_graph_path_before",
    "is_vul",
)


def _slim_record(obj: Dict[str, Any]) -> Dict[str, Any]:
    """Strip heavy code/diff strings so peak RAM stays minimal."""
    return {k: obj.get(k) for k in KEEP_FIELDS}


def _iter_json_array_stdlib(path: Path, chunk_size: int = 4 * 1024 * 1024) -> Iterator[Dict[str, Any]]:
    """Pure-Python streaming parser for a top-level JSON array of objects."""
    decoder = json.JSONDecoder()
    buf = ""
    in_array = False

    with path.open("r", encoding="utf-8") as fh:
        while True:
            chunk = fh.read(chunk_size)
            eof = not chunk
            buf += chunk

            pos = 0
            n = len(buf)

            if not in_array:
                while pos < n and buf[pos] in " \t\r\n":
                    pos += 1
                if pos < n:
                    if buf[pos] != "[":
                        raise ValueError(
                            f"Expected top-level JSON array '[' in {path}, got {buf[pos]!r}"
                        )
                    in_array = True
                    pos += 1

            while in_array:
                while pos < n and buf[pos] in " \t\r\n,":
                    pos += 1
                if pos >= n:
                    break
                if buf[pos] == "]":
                    return
                try:
                    obj, next_pos = decoder.raw_decode(buf, pos)
                except json.JSONDecodeError:
                    # Incomplete object at chunk boundary; read more unless EOF.
                    if eof:
                        raise
                    break
                if isinstance(obj, dict):
                    yield _slim_record(obj)
                pos = next_pos

            buf = buf[pos:]
            if eof:
                break


def iter_megavul_metadata(json_path: str | Path) -> Iterator[Dict[str, Any]]:
    """Yield lightweight metadata dicts from megavul_simple.json with O(1) RAM."""
    path = Path(json_path)
    if not path.is_file():
        raise FileNotFoundError(f"Metadata JSON not found: {path}")

    if HAS_IJSON:
        with path.open("rb") as fh:
            for obj in ijson.items(fh, "item"):
                if isinstance(obj, dict):
                    yield _slim_record(obj)
    else:
        yield from _iter_json_array_stdlib(path)
