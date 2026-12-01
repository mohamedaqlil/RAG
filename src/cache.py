"""Provide persistent caching utilities for retrieval results."""

import hashlib
import json
from pathlib import Path


def manifest_fingerprint(
    manifest: dict[str, str],
) -> str:
    """Compute a stable fingerprint for a corpus manifest."""
    content = json.dumps(manifest, sort_keys=True)
    h = hashlib.sha256(content.encode("utf-8"))
    return h.hexdigest()


def make_query_cache_key(
    query: str,
    k: int,
    corpus_fingerprint: str,
) -> str:
    """Build a cache key from the query, retrieval size, and corpus."""
    data = {
        "query": query,
        "k": k,
        "corpus_fingerprint": corpus_fingerprint,
    }
    content = json.dumps(data, sort_keys=True)
    h = hashlib.sha256(content.encode("utf-8"))
    return h.hexdigest()


def load_query_cache(path: str | Path) -> dict[str, str]:
    """Load and validate the persisted query cache."""
    if not Path(path).exists():
        return {}

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError("Invalid query cache JSON") from exc

    if isinstance(data, dict) and all(
        isinstance(k, str) and isinstance(v, str)
        for k, v in data.items()
    ):
        return data

    raise ValueError("Invalid query cache format")


def save_query_cache(cache: dict[str, str], path: str | Path) -> Path:
    """Persist the query cache to disk."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    json_data = json.dumps(cache, indent=2)
    output_path.write_text(json_data, encoding="utf-8")
    return output_path
