from abc import ABC, abstractmethod


class EmbeddingProvider(ABC):
    """Abstract interface for generating vector embeddings."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Convert a list of text strings into vector embeddings."""
        pass

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Convert a query string into a single vector embedding."""
        pass
