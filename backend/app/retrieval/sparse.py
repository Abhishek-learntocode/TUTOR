import logging
import os
import pickle
import re
from rank_bm25 import BM25Okapi

from app.models.chunk import Chunk, RetrievedChunk
from app.models.retrieval import RetrievalFilters

logger = logging.getLogger(__name__)


def tokenize(text: str) -> list[str]:
    """Simple lower-case word tokenization."""
    return re.findall(r"\w+", text.lower())


class SparseRetriever:
    """Sparse lexical retriever using BM25 with local metadata persistence."""

    def __init__(self, storage_path: str):
        self.storage_path = storage_path
        os.makedirs(self.storage_path, exist_ok=True)
        self.bm25_file = os.path.join(self.storage_path, "bm25.pkl")
        self.chunks: list[Chunk] = []
        self.bm25: BM25Okapi | None = None
        self._load()

    def _load(self) -> None:
        """Load chunk metadata and rebuild BM25 index if available."""
        if os.path.exists(self.bm25_file):
            try:
                with open(self.bm25_file, "rb") as f:
                    data = pickle.load(f)
                    self.chunks = data.get("chunks", [])
                    corpus = [tokenize(c.content) for c in self.chunks]
                    if corpus:
                        self.bm25 = BM25Okapi(corpus)
                logger.info(f"Loaded BM25 index with {len(self.chunks)} chunks from {self.storage_path}")
            except Exception as e:
                logger.error(f"Failed to load BM25 index, initializing empty index: {e}")
                self.chunks = []
                self.bm25 = None

    def _save(self) -> None:
        """Save chunk metadata to disk."""
        try:
            with open(self.bm25_file, "wb") as f:
                pickle.dump({"chunks": self.chunks}, f)
            logger.info(f"Saved BM25 index metadata with {len(self.chunks)} chunks to {self.storage_path}")
        except Exception as e:
            logger.error(f"Failed to save BM25 index metadata: {e}")

    def index(self, chunks: list[Chunk]) -> None:
        """Add new chunks to the BM25 corpus and update index."""
        if not chunks:
            return

        self.chunks.extend(chunks)
        corpus = [tokenize(c.content) for c in self.chunks]
        self.bm25 = BM25Okapi(corpus)
        self._save()

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        filters: RetrievalFilters | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top_k lexically relevant chunks using BM25."""
        if not self.bm25 or not self.chunks:
            return []

        tokens = tokenize(query)
        if not tokens:
            return []

        query_token_set = set(tokens)
        scores = self.bm25.get_scores(tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        results: list[RetrievedChunk] = []
        for idx in top_indices:
            chunk = self.chunks[idx]
            chunk_token_set = set(tokenize(chunk.content))
            
            # Require at least one token match for sparse retrieval candidate
            overlap = query_token_set.intersection(chunk_token_set)
            if not overlap:
                continue

            score = float(scores[idx])

            if filters:
                if filters.document_ids and chunk.document_id not in filters.document_ids:
                    continue
                if filters.page_numbers and chunk.page_number not in filters.page_numbers:
                    continue

            results.append(RetrievedChunk(chunk=chunk, score=score))
            if len(results) == top_k:
                break

        return results
