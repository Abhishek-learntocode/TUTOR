import logging
from app.embeddings.base import EmbeddingProvider
from app.models.chunk import RetrievedChunk
from app.models.retrieval import RetrievalFilters
from app.vector_store.base import VectorStore

logger = logging.getLogger(__name__)


class DenseRetriever:
    """Dense vector retriever using VectorStore and EmbeddingProvider."""

    def __init__(self, vector_store: VectorStore, embeddings: EmbeddingProvider):
        self.vector_store = vector_store
        self.embeddings = embeddings

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        filters: RetrievalFilters | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top_k vector-closest chunks for query with optional metadata filtering."""
        query_embedding = self.embeddings.embed_query(query)
        search_k = top_k * 3 if filters else top_k
        candidates = self.vector_store.search(query_embedding, top_k=search_k)

        if not filters:
            return candidates[:top_k]

        filtered: list[RetrievedChunk] = []
        for item in candidates:
            chunk = item.chunk
            if filters.document_ids and chunk.document_id not in filters.document_ids:
                continue
            if filters.page_numbers and chunk.page_number not in filters.page_numbers:
                continue
            filtered.append(item)
            if len(filtered) == top_k:
                break

        return filtered
