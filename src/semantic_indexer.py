"""Semantic vector index for repository chunks."""

import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from src.internal_types import Source


class SemanticIndex:
    """Store normalized semantic embeddings and their chunk identifiers."""

    def __init__(self, model_name: str) -> None:
        """Initialize an empty semantic index."""
        self.model_name = model_name
        self.model = SentenceTransformer(self.model_name)
        self.chunk_ids: list[str] = []
        self.embeddings = np.empty((0, 0), dtype=np.float32)

    def build(
        self,
        docmap: dict[str, Source],
    ) -> None:
        """Build semantic embeddings for the provided document map."""
        self.chunk_ids = list(docmap.keys())

        texts = [
            docmap[chunk_id]["content"] for chunk_id in self.chunk_ids
        ]

        self.embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        if len(self.chunk_ids) != self.embeddings.shape[0]:
            raise ValueError("Chunk IDs and embeddings are out of sync")

    def search(
        self,
        query: str,
        k: int = 5,
    ) -> list[tuple[str, float]]:
        """Search the semantic index for chunks relevant to a query."""
        query_embedding = self.model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        scores = self.embeddings @ query_embedding
        sorted_ids = np.argsort(-scores, kind="stable")
        sorted_scores = []
        for i in sorted_ids[:k]:
            sorted_scores.append((self.chunk_ids[i], scores[i]))

        return sorted_scores

    def save(
            self, embeddings_path: str | Path, metadata_path: str | Path
    ) -> None:
        """Persist semantic embeddings and metadata to disk."""
        embeddings_path = Path(embeddings_path)
        embeddings_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(embeddings_path, self.embeddings)

        metadata_path = Path(metadata_path)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "model_name": self.model_name,
            "chunk_ids": self.chunk_ids,
        }
        with open(metadata_path, mode="w", encoding="utf-8") as f:
            json.dump(metadata, f)

    @classmethod
    def load(
        cls, embeddings_path: str | Path, metadata_path: str | Path
    ) -> "SemanticIndex":
        """Load a persisted semantic index from disk."""
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            if (
                not isinstance(metadata, dict)
                or not isinstance(metadata.get("model_name"), str)
                or not isinstance(metadata.get("chunk_ids"), list)
            ):
                raise ValueError("Invalid semantic metadata format")

            index = cls(metadata["model_name"])

            # restore:
            index.chunk_ids = metadata["chunk_ids"]
            index.embeddings = np.load(embeddings_path)
        except FileNotFoundError as exc:
            raise ValueError(
                f"Semantic index file not found: {exc.filename}"
                ) from exc

        if len(index.chunk_ids) != index.embeddings.shape[0]:
            raise ValueError("Chunk IDs and embeddings are out of sync")

        return index
