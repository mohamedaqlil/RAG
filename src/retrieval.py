"""Retrieve relevant source chunks for individual questions and datasets."""

import json
from pathlib import Path

from tqdm import tqdm
from src.hybrid_retrieval import HybridRetriever

from src.augmentation import build_context, to_minimal_sources
from src.indexer import USE_STEMMING, BM25ContextIndex, tokenize_text
from src.internal_types import Source
from src.io import (
    load_dataset,
    save_results,
)
from src.models import (
    MinimalSearchResults,
    RagDataset,
    StudentSearchResults,
    UnansweredQuestion,
)
from typing import cast


def search_query(
    query: str, k: int, index: BM25ContextIndex, docmap: dict[str, Source]
) -> MinimalSearchResults:
    """Search for source chunks relevant to a query."""
    question = UnansweredQuestion(question=query)
    return search_question(question, k, index, docmap)


def hybrid_search_query(
    query: str,
    k: int,
    hybrid_retriever: HybridRetriever,
    docmap: dict[str, Source],
) -> MinimalSearchResults:
    """Run hybrid retrieval for a single query."""
    question = UnansweredQuestion(question=query)
    return hybrid_search_question(question, k, hybrid_retriever, docmap)


def search_question(
    question: UnansweredQuestion,
    k: int,
    index: BM25ContextIndex,
    docmap: dict[str, Source],
) -> MinimalSearchResults:
    """Retrieve relevant source chunks for a question."""
    if k < 0:
        raise ValueError("k must be greater than or equal to 0")

    if not question.question.strip():
        raise ValueError("Query must not be empty")

    query_tokens = tokenize_text(
        question.question,
        use_stemming=USE_STEMMING,
    )
    stopwords = {
        "what", "how", "doe", "the", "is",
        "of", "are", "on", "in",
    }
    query_tokens = [token for token in query_tokens if token not in stopwords]
    results = index.search(query_tokens, k=k)

    sources = build_context(results, docmap)

    minimal_sources = to_minimal_sources(sources)
    return MinimalSearchResults(
        question_id=question.question_id,
        question=question.question,
        retrieved_sources=minimal_sources,
    )


def hybrid_search_question(
    question: UnansweredQuestion,
    k: int,
    hybrid_retriever: HybridRetriever,
    docmap: dict[str, Source],
) -> MinimalSearchResults:
    """Run hybrid retrieval for an unanswered question."""
    if k < 0:
        raise ValueError("k must be greater than or equal to 0")

    if not question.question.strip():
        raise ValueError("Query must not be empty")

    results = hybrid_retriever.hybrid_search(question.question, 60, k=k)

    sources = build_context(results, docmap)

    minimal_sources = to_minimal_sources(sources)
    return MinimalSearchResults(
        question_id=question.question_id,
        question=question.question,
        retrieved_sources=minimal_sources,
    )


def search_questions(
    dataset: RagDataset,
    k: int,
    index: BM25ContextIndex,
    docmap: dict[str, Source],
) -> StudentSearchResults:
    """Retrieve relevant source chunks for all questions in a dataset."""
    search_results: list[MinimalSearchResults] = []
    for question in tqdm(dataset.rag_questions, desc="Searching"):
        search_results.append(search_question(question, k, index, docmap))
    return StudentSearchResults(search_results=search_results, k=k)


def search_dataset(
    path: str | Path,
    k: int,
    save_directory: str | Path,
    index: BM25ContextIndex,
    docmap: dict[str, Source],
) -> Path:
    """Search a dataset and save the retrieval results as JSON."""
    dataset = load_dataset(path)
    search_results = search_questions(dataset, k, index, docmap)
    output_path = save_results(
        search_results, save_directory, Path(path).name
    )
    return output_path


def load_search_artifacts(
    index_path: str | Path,
    docmap_path: str | Path,
) -> tuple[BM25ContextIndex, dict[str, Source]]:
    """Load the persisted BM25 index and document map."""
    try:
        index = BM25ContextIndex.load(index_path)
    except FileNotFoundError as exc:
        raise ValueError(f"Index file not found: {index_path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid index file: {index_path}") from exc
    docmap = load_docmap(docmap_path)
    return index, docmap


def load_docmap(
    docmap_path: str | Path,
) -> dict[str, Source]:
    """Load a persisted document map from disk."""
    try:
        json_data = Path(docmap_path).read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ValueError(f"Docmap file not found: {docmap_path}") from exc
    try:
        docmap = json.loads(json_data)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid docmap file: {docmap_path}") from exc

    return cast(dict[str, Source], docmap)
