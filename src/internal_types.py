"""Define internal runtime types used across the RAG pipeline."""

from typing import TypedDict

from typing_extensions import NotRequired


class Source(TypedDict):
    """Represent an internal source chunk with its text and metadata."""

    file_path: str
    first_character_index: int
    last_character_index: int
    content: str
    chunk_id: NotRequired[str]
    score: NotRequired[float]


class Combined(TypedDict):
    """Represent ranking information for a hybrid search result."""

    id: str
    bm25_rank: int | None
    semantic_rank: int | None
    rrf_score: float
