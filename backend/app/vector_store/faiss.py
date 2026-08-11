import logging
import os
import pickle
import numpy as np
import faiss

from app.models.chunk import Chunk, RetrievedChunk
from app.vector_store.base import VectorStore

logger = logging.getLogger(__name__)


class FAISSVectorStore(VectorStore):
    """FAISS-backed vector store implementation storing vectors in FAISS index

    and chunk domain metadata in local file storage.
    """

    def __init__(self, storage_path: str):
        self.storage_path = storage_path
        os.makedirs(self.storage_path, exist_ok=True)
        self.index_file = os.path.join(self.storage_path, "index.faiss")
        self.metadata_file = os.path.join(self.storage_path, "metadata.pkl")

        self.index: faiss.Index | None = None
        self.chunks: list[Chunk] = []

        self._load_store()

    def _load_store(self) -> None:
        """Load FAISS index and chunk metadata from disk if available."""
        if os.path.exists(self.index_file) and os.path.exists(self.metadata_file):
            try:
                self.index = faiss.read_index(self.index_file)
                with open(self.metadata_file, "rb") as f:
                    self.chunks = pickle.load(f)
                logger.info(f"Loaded FAISS index with {self.index.ntotal} vectors from {self.storage_path}")
            except Exception as e:
                logger.error(f"Error loading existing vector store, initializing empty store: {e}")
                self.index = None
                self.chunks = []

    def _save_store(self) -> None:
        """Save FAISS index and chunk metadata to disk."""
        if self.index is not None:
            faiss.write_index(self.index, self.index_file)
            with open(self.metadata_file, "wb") as f:
                pickle.dump(self.chunks, f)
            logger.info(f"Saved FAISS index with {self.index.ntotal} vectors to {self.storage_path}")

    def add(
        self,
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ) -> None:
        """Add new chunks and embeddings to FAISS index."""
        if not chunks or not embeddings:
            return

        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings")

        vectors = np.array(embeddings, dtype=np.float32)

        # Initialize index if first insertion
        if self.index is None:
            dimension = vectors.shape[1]
            self.index = faiss.IndexFlatL2(dimension)

        self.index.add(vectors)
        self.chunks.extend(chunks)
        self._save_store()

    def search(
        self,
        embedding: list[float],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Search for top_k closest chunks to query embedding."""
        if self.index is None or self.index.ntotal == 0 or not self.chunks:
            return []

        actual_k = min(top_k, self.index.ntotal)
        query_vec = np.array([embedding], dtype=np.float32)

        distances, indices = self.index.search(query_vec, actual_k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[idx]
            # Convert L2 distance to a score representation
            score = float(dist)
            results.append(RetrievedChunk(chunk=chunk, score=score))

        return results

    def delete(
        self,
        chunk_ids: list[str],
    ) -> None:
        """Delete chunks matching specified chunk IDs and rebuild index."""
        if not chunk_ids or self.index is None or not self.chunks:
            return

        delete_set = set(chunk_ids)
        kept_chunks: list[Chunk] = []
        kept_indices: list[int] = []

        for i, chunk in enumerate(self.chunks):
            if chunk.id not in delete_set:
                kept_chunks.append(chunk)
                kept_indices.append(i)

        if len(kept_chunks) == len(self.chunks):
            return  # Nothing to delete

        if not kept_chunks:
            # All chunks deleted
            self.index = None
            self.chunks = []
            if os.path.exists(self.index_file):
                os.remove(self.index_file)
            if os.path.exists(self.metadata_file):
                os.remove(self.metadata_file)
            return

        # Extract vectors for kept indices from existing FAISS index
        dimension = self.index.d
        new_index = faiss.IndexFlatL2(dimension)
        
        # Reconstruct vectors for kept indices
        vectors = np.zeros((len(kept_indices), dimension), dtype=np.float32)
        for new_idx, old_idx in enumerate(kept_indices):
            vectors[new_idx] = self.index.reconstruct(old_idx)

        new_index.add(vectors)
        self.index = new_index
        self.chunks = kept_chunks
        self._save_store()
