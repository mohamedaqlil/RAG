"""Provide incremental updates for lexical and semantic indexes."""

import hashlib
import json
from pathlib import Path

import numpy as np

from src.chunking import chunk_markdown, chunk_py, file_discovery
from src.indexer import (
    BM25ContextIndex,
    bm25_inverse_document_frequency,
    build_body_corpus,
    build_docmap,
    build_search_corpus,
    save_docmap,
    term_counts,
)
from src.internal_types import Source
from src.retrieval import load_search_artifacts
from src.semantic_indexer import SemanticIndex


def hash_file(path: str | Path) -> str:
    """Compute the SHA-256 digest of a file."""
    with open(path, "rb") as f:
        content = f.read()
    h = hashlib.sha256(content)
    return h.hexdigest()


def detect_changes(
    old_manifest: dict[str, str],
    current_manifest: dict[str, str],
) -> tuple[set[str], set[str], set[str]]:
    """Detect changed, added, and deleted files between manifests."""
    changed = set()
    added = set()
    deleted = set()
    for path, current_hash in current_manifest.items():
        if path in old_manifest:
            if old_manifest[path] != current_hash:
                changed.add(path)
            else:
                continue
        else:
            added.add(path)

    for path in old_manifest:
        if path not in current_manifest:
            deleted.add(path)

    return changed, added, deleted


def build_manifest(paths: list[Path]) -> dict[str, str]:
    """Build a file manifest containing paths and content hashes."""
    manifest: dict[str, str] = {}
    for path in paths:
        path_hash = hash_file(path)
        manifest[str(path)] = path_hash

    return manifest


def save_manifest(manifest: dict[str, str], path: str | Path) -> Path:
    """Persist a file manifest to disk."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    json_data = json.dumps(manifest, indent=2)
    output_path.write_text(json_data, encoding="utf-8")
    return output_path


def load_manifest(path: str | Path) -> dict[str, str]:
    """Load and validate a persisted file manifest."""
    if not Path(path).exists():
        return {}

    with open(path, "r") as f:
        data = json.load(f)
    if isinstance(data, dict) and all(
        isinstance(key, str) and isinstance(value, str)
        for key, value in data.items()
    ):
        return data

    raise ValueError("Invalid manifest format")


def remove_file_chunks(
    docmap: dict[str, Source],
    file_paths: set[str],
) -> None:
    """Remove chunks belonging to the specified files from a document map."""
    remove_chunks = []
    for chunk_id, source in docmap.items():
        if source["file_path"] in file_paths:
            remove_chunks.append(chunk_id)

    for chunk_id in remove_chunks:
        docmap.pop(chunk_id, None)


def get_chunk_ids_for_files(
    docmap: dict[str, Source],
    file_paths: set[str],
) -> list[str]:
    """Return chunk identifiers belonging to the specified files."""
    chunks_ids = []
    for chunk_id, source in docmap.items():
        if source["file_path"] in file_paths:
            chunks_ids.append(chunk_id)
    return chunks_ids


def build_docmap_for_files(file_paths: set[str]) -> dict[str, Source]:
    """Chunk the specified files and build their document map."""
    paths = [Path(path) for path in file_paths]
    chunks = chunk_markdown(paths) + chunk_py(paths)
    return build_docmap(chunks)


def remove_doc_from_bm25(index: BM25ContextIndex, doc_id: str) -> None:
    """Remove a document from the BM25 index."""
    remove_tokens = []
    index.doc_lengths.pop(doc_id, None)
    for token, docs in index.inverted_index.items():
        docs.pop(doc_id, None)
        if not docs:
            remove_tokens.append(token)
    for token in remove_tokens:
        index.inverted_index.pop(token, None)


def add_doc_to_bm25(
    index: BM25ContextIndex,
    doc_id: str,
    search_tokens: list[str],
    body_tokens: list[str],
) -> None:
    """Add a document and its tokens to the BM25 index."""
    counts = term_counts(search_tokens)
    index.doc_lengths[doc_id] = len(body_tokens)
    for token, count in counts.items():
        index.inverted_index.setdefault(token, {})[doc_id] = count


def recompute_bm25_stats(
    index: BM25ContextIndex, docmap: dict[str, Source]
) -> None:
    """Match the full index's body-only IDF and length statistics."""
    body_corpus = build_body_corpus(docmap)
    if not body_corpus:
        index.idf = {}
        index.avgdl = 0.0
        return

    index.idf = bm25_inverse_document_frequency(body_corpus)
    index.avgdl = sum(len(tokens) for tokens in body_corpus.values()) / len(
        body_corpus
    )


def update_bm25(
    index: BM25ContextIndex,
    old_docmap: dict[str, Source],
    new_docmap: dict[str, Source],
    changed: set[str],
    deleted: set[str],
) -> BM25ContextIndex:
    """Update the BM25 index for changed and deleted files."""
    file_paths = changed | deleted
    ids = get_chunk_ids_for_files(old_docmap, file_paths)
    for i in ids:
        remove_doc_from_bm25(index, i)

    search_corpus = build_search_corpus(new_docmap)
    body_corpus = build_body_corpus(new_docmap)

    for chunk_id, tokens in search_corpus.items():
        add_doc_to_bm25(index, chunk_id, tokens, body_corpus[chunk_id])

    updated_docmap = dict(old_docmap)
    remove_file_chunks(updated_docmap, changed | deleted)
    updated_docmap.update(new_docmap)
    recompute_bm25_stats(index, updated_docmap)
    return index


def remove_docs_from_semantic(
    index: SemanticIndex,
    doc_ids: set[str],
) -> None:
    """Remove selected document embeddings from the semantic index."""
    keep_mask = [chunk_id not in doc_ids for chunk_id in index.chunk_ids]
    index.embeddings = index.embeddings[keep_mask]
    index.chunk_ids = [
        chunk_id
        for chunk_id, keep in zip(index.chunk_ids, keep_mask)
        if keep
    ]


def add_docs_to_semantic(
    index: SemanticIndex,
    new_docmap: dict[str, Source],
) -> None:
    """Embed and add new documents to the semantic index."""
    if not new_docmap:
        return

    doc_ids = []
    texts = []
    for doc_id, source in new_docmap.items():
        doc_ids.append(doc_id)
        texts.append(source["content"])
    embeddings = index.model.encode(
        texts, normalize_embeddings=True, convert_to_numpy=True
    )
    if len(index.chunk_ids) == 0:
        index.embeddings = embeddings
    else:
        index.embeddings = np.concatenate(
            [index.embeddings, embeddings], axis=0
        )
    index.chunk_ids.extend(doc_ids)


def update_semantic(
    index: SemanticIndex,
    old_docmap: dict[str, Source],
    new_docmap: dict[str, Source],
    changed: set[str],
    deleted: set[str],
) -> SemanticIndex:
    """Update semantic embeddings for changed and deleted files."""
    file_paths = changed | deleted
    ids = get_chunk_ids_for_files(old_docmap, file_paths)
    remove_docs_from_semantic(index, set(ids))

    add_docs_to_semantic(index, new_docmap)

    return index


def incremental_index(
    raw_dir: str | Path = "data/raw",
    manifest_path: str | Path = "data/processed/manifest.json",
    docmap_path: str | Path = "data/processed/docmap.json",
    bm25_index_path: str | Path = "data/processed/bm25_index.json",
    semantic_embeddings_path: (
        str | Path
    ) = "data/processed/semantic_embeddings.npy",
    semantic_metadata_path: (
        str | Path
    ) = "data/processed/semantic_metadata.json",
) -> None:
    """Update persisted indexes for changed, added, and deleted files."""
    old_manifest = load_manifest(manifest_path)
    paths = file_discovery(Path(raw_dir))
    new_manifest = build_manifest(paths)
    changed, added, deleted = detect_changes(old_manifest, new_manifest)

    if not changed and not added and not deleted:
        return

    index, docmap = load_search_artifacts(
        bm25_index_path,
        docmap_path,
    )

    semantic_index = SemanticIndex.load(
        semantic_embeddings_path, semantic_metadata_path
    )

    new_docmap = build_docmap_for_files(added | changed)
    update_bm25(
        index,
        docmap,
        new_docmap,
        changed,
        deleted,
    )
    update_semantic(semantic_index, docmap, new_docmap, changed, deleted)
    remove_file_chunks(docmap, changed | deleted)
    docmap.update(new_docmap)
    index.save(bm25_index_path)
    save_docmap(docmap, docmap_path)
    semantic_index.save(semantic_embeddings_path, semantic_metadata_path)
    save_manifest(new_manifest, manifest_path)
