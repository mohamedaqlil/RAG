"""Provide hybrid lexical and semantic retrieval."""

from src.indexer import USE_STEMMING, BM25ContextIndex, tokenize_text
from src.internal_types import Combined
from src.semantic_indexer import SemanticIndex


class HybridRetriever:
    """Combine BM25 and semantic retrieval results."""

    def __init__(
            self, idx: BM25ContextIndex,
            semantic_idx: SemanticIndex,
            bm25_weight: float = 1.0,
            semantic_weight: float = 1.0,
    ) -> None:
        """Initialize the hybrid retriever."""
        self.idx = idx
        self.semantic_idx = semantic_idx
        self.bm25_weight = bm25_weight
        self.semantic_weight = semantic_weight

    def hybrid_search(
            self,
            query: str,
            c: int, k:
            int = 5
    ) -> list[tuple[str, float]]:
        """Retrieve and fuse lexical and semantic search results."""
        fetch_limit = k * 20
        query_tokens = tokenize_text(
            query,
            use_stemming=USE_STEMMING,
        )
        bm25_results = self.idx.search(query_tokens, k=fetch_limit)
        semantic_results = self.semantic_idx.search(query, k=fetch_limit)
        return rrf_search(
            bm25_results,
            semantic_results,
            c,
            k,
            bm25_weight=self.bm25_weight,
            semantic_weight=self.semantic_weight,
        )


def rrf_score(rank: int, c: int = 60) -> float:
    """Compute the reciprocal rank fusion score for a rank."""
    return 1 / (c + rank)


def rrf_search(
    bm25_results: list[tuple[str, float]],
    semantic_results: list[tuple[str, float]],
    c: int,
    k: int = 5,
    bm25_weight: float = 1.0,
    semantic_weight: float = 1.0,
) -> list[tuple[str, float]]:
    """Fuse lexical and semantic rankings using reciprocal rank fusion."""
    combined: dict[str, Combined] = {}
    for rank, (doc_id, _) in enumerate(bm25_results, start=1):
        if doc_id in combined:
            combined[doc_id]["bm25_rank"] = rank
            continue
        combined[doc_id] = {
            "bm25_rank": rank,
            "semantic_rank": None,
            "id": doc_id,
            "rrf_score": 0.0,
        }

    for rank, (doc_id, _) in enumerate(semantic_results, start=1):
        if doc_id in combined:
            combined[doc_id]["semantic_rank"] = rank
            continue
        combined[doc_id] = {
            "bm25_rank": None,
            "semantic_rank": rank,
            "id": doc_id,
            "rrf_score": 0.0,
        }

    for doc_id, doc in combined.items():
        bm25_rank = doc["bm25_rank"]
        semantic_rank = doc["semantic_rank"]
        total: float = 0.0
        if semantic_rank is not None:
            total += semantic_weight * rrf_score(semantic_rank, c)

        if bm25_rank is not None:
            total += bm25_weight * rrf_score(bm25_rank, c)
        combined[doc_id]["rrf_score"] = total
    top_docs = sorted(
        combined.values(),
        key=lambda item: item["rrf_score"],
        reverse=True,
    )
    search_results = [(doc["id"], doc["rrf_score"]) for doc in top_docs]
    return search_results[:k]
