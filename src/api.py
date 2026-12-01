"""Expose the RAG pipeline through a local HTTP API."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request

from src.generation import load_model, to_answered_result
from src.hybrid_retrieval import HybridRetriever
from src.models import (
    MinimalSearchResults,
    QueryRequest,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from src.retrieval import (
    hybrid_search_query,
    load_search_artifacts,
    search_query,
)
from src.semantic_indexer import SemanticIndex


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load BM25 at startup; load optional or expensive resources as needed."""
    index, docmap = load_search_artifacts(
        index_path="data/processed/bm25_index.json",
        docmap_path="data/processed/docmap.json",
    )
    app.state.index = index
    app.state.docmap = docmap
    app.state.hybrid_retriever = None

    embeddings_path = Path("data/processed/semantic_embeddings.npy")
    metadata_path = Path("data/processed/semantic_metadata.json")
    if embeddings_path.is_file() and metadata_path.is_file():
        semantic_index = SemanticIndex.load(embeddings_path, metadata_path)
        app.state.hybrid_retriever = HybridRetriever(index, semantic_index)

    app.state.tokenizer = None
    app.state.model = None
    yield


app = FastAPI(lifespan=lifespan)


def retrieve_query(
    body: QueryRequest, request: Request
) -> MinimalSearchResults:
    """Use hybrid retrieval if built; otherwise use mandatory BM25 search."""
    hybrid_retriever = request.app.state.hybrid_retriever
    if hybrid_retriever is not None:
        return hybrid_search_query(
            body.query, body.k, hybrid_retriever, request.app.state.docmap
        )
    return search_query(
        body.query, body.k,
        request.app.state.index, request.app.state.docmap,
    )


@app.post("/search")
def handle_query_search(
    body: QueryRequest, request: Request
) -> StudentSearchResults:
    """Return source chunks through hybrid or lexical retrieval."""
    search_result = retrieve_query(body, request)
    return StudentSearchResults(search_results=[search_result], k=body.k)


@app.post("/answer")
def handle_query_answer(
    body: QueryRequest, request: Request
) -> StudentSearchResultsAndAnswer:
    """Answer a question, loading the language model only when needed."""
    search_result = retrieve_query(body, request)
    if request.app.state.tokenizer is None:
        tokenizer, model = load_model()
        request.app.state.tokenizer = tokenizer
        request.app.state.model = model

    minimal_answer = to_answered_result(
        search_result, request.app.state.tokenizer, request.app.state.model
    )
    return StudentSearchResultsAndAnswer(
        search_results=[minimal_answer], k=body.k
    )
