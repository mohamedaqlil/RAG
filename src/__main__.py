"""Expose the RAG pipeline through the command-line interface."""

import sys
from pathlib import Path

import fire

from src.cache import (
    load_query_cache,
    make_query_cache_key,
    manifest_fingerprint,
    save_query_cache,
)
from src.chunking import file_discovery
from src.evaluation import evaluate as run_evaluate
from src.generation import answer_dataset as run_answer_dataset
from src.generation import generate_answer
from src.hybrid_retrieval import HybridRetriever
from src.incremental_indexer import (
    build_manifest,
    incremental_index,
    load_manifest,
    save_manifest,
)
from src.indexer import build_index
from src.models import StudentSearchResults
from src.retrieval import (
    hybrid_search_query,
    load_docmap,
    load_search_artifacts,
    search_query,
)
from src.retrieval import search_dataset as run_search_dataset
from src.semantic_indexer import SemanticIndex


def semantic_index(
    raw_dir: str | Path = "data/raw",
    manifest_path: str | Path = "data/processed/manifest.json",
    docmap_path: str | Path = "data/processed/docmap.json",
    semantic_embeddings_path: (
        str | Path
    ) = "data/processed/semantic_embeddings.npy",
    semantic_metadata_path: (
        str | Path
    ) = "data/processed/semantic_metadata.json",
    model_name: str = "all-MiniLM-L6-v2",
) -> None:
    """Build and persist the semantic index and corpus manifest."""
    docmap = load_docmap(docmap_path)
    semantic_index = SemanticIndex(model_name)
    semantic_index.build(docmap)
    semantic_index.save(semantic_embeddings_path, semantic_metadata_path)
    paths = file_discovery(Path(raw_dir))
    manifest = build_manifest(paths)
    save_manifest(manifest, manifest_path)


def search(
    query: str,
    k: int = 5,
    index_path: str | Path = "data/processed/bm25_index.json",
    docmap_path: str | Path = "data/processed/docmap.json",
) -> str:
    """Search for source chunks relevant to a single query."""
    index, docmap = load_search_artifacts(index_path, docmap_path)
    search_result = search_query(query, k, index, docmap)
    result = StudentSearchResults(search_results=[search_result], k=k)
    return result.model_dump_json(indent=2)


def hybrid_search(
    query: str,
    manifest_path: str | Path = "data/processed/manifest.json",
    query_cache_path: str | Path = "data/processed/query_cache.json",
    semantic_embeddings_path: (
        str | Path
    ) = "data/processed/semantic_embeddings.npy",
    semantic_metadata_path: (
        str | Path
    ) = "data/processed/semantic_metadata.json",
    k: int = 5,
    index_path: str | Path = "data/processed/bm25_index.json",
    docmap_path: str | Path = "data/processed/docmap.json",
) -> str:
    """Run cached hybrid retrieval for a single query."""
    manifest = load_manifest(manifest_path)
    fingerprint = manifest_fingerprint(manifest)
    cache_key = make_query_cache_key(query, k, fingerprint)
    cache = load_query_cache(query_cache_path)
    if cache_key in cache:
        return cache[cache_key]

    index, docmap = load_search_artifacts(index_path, docmap_path)
    semantic_index = SemanticIndex.load(
        semantic_embeddings_path, semantic_metadata_path
    )
    search_result = hybrid_search_query(
        query, k, HybridRetriever(index, semantic_index), docmap
    )
    result = StudentSearchResults(search_results=[search_result], k=k)
    json_res = result.model_dump_json(indent=2)
    cache[cache_key] = json_res
    save_query_cache(cache, query_cache_path)
    return json_res


def search_dataset(
    dataset_path: str | Path,
    k: int = 5,
    save_directory: str | Path = "data/output",
    index_path: str | Path = "data/processed/bm25_index.json",
    docmap_path: str | Path = "data/processed/docmap.json",
) -> Path:
    """Search all questions in a dataset and save the results."""
    index, docmap = load_search_artifacts(index_path, docmap_path)
    output_path = run_search_dataset(
        dataset_path, k, save_directory, index, docmap
    )
    return output_path


def answer(
    query: str,
    k: int = 5,
    index_path: str | Path = "data/processed/bm25_index.json",
    docmap_path: str | Path = "data/processed/docmap.json",
) -> str:
    """Retrieve context and generate an answer for a single query."""
    index, docmap = load_search_artifacts(index_path, docmap_path)
    result = generate_answer(query, k, index, docmap)
    return result.model_dump_json(indent=2)


def answer_dataset(
    student_search_results_path: str | Path,
    save_directory: str | Path = "data/output",
) -> Path:
    """Generate and save answers for persisted search results."""
    output_path = run_answer_dataset(
        student_search_results_path, save_directory
    )
    return output_path


def evaluate(
    student_search_results_path: str | Path, dataset_path: str | Path
) -> float:
    """Evaluate persisted search results against a reference dataset."""
    recall = run_evaluate(student_search_results_path, dataset_path)
    return recall


commands = {
    "index": build_index,
    "semantic_index": semantic_index,
    "search": search,
    "hybrid_search": hybrid_search,
    "search_dataset": search_dataset,
    "answer": answer,
    "answer_dataset": answer_dataset,
    "evaluate": evaluate,
    "incremental_index": incremental_index,
}

if __name__ == "__main__":
    try:
        fire.Fire(commands)
    except ValueError as exc:
        print(f"Error: {exc}")
        sys.exit(1)
    except Exception as exc:
        print(f"Unexpected error: {exc}")
        sys.exit(1)
