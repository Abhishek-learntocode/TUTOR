from abc import ABC, abstractmethod
from app.models.chunk import Chunk, RetrievedChunk


class VectorStore(ABC):
    """Abstract interface for vector index storage and retrieval."""

    @abstractmethod
    def add(
        self,
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ) -> None:
        """Add document chunks and their corresponding embeddings to the vector store."""
        pass

    @abstractmethod
    def search(
        self,
        embedding: list[float],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Retrieve top_k most similar chunks for a given query embedding."""
        pass

    @abstractmethod
    def delete(
        self,
        chunk_ids: list[str],
    ) -> None:
        """Delete chunks by their IDs from the vector store."""
        pass
