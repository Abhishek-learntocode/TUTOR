from app.models.chunk import Chunk, RetrievedChunk


class ResultFusion:
    """Rank fusion module using Reciprocal Rank Fusion (RRF)."""

    def __init__(self, rrf_k: int = 60):
        self.rrf_k = rrf_k

    def fuse(
        self,
        dense_results: list[RetrievedChunk],
        sparse_results: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Combine dense and sparse search result lists using Reciprocal Rank Fusion."""
        rrf_scores: dict[str, float] = {}
        chunk_map: dict[str, Chunk] = {}

        # Process dense results
        for rank, item in enumerate(dense_results):
            chunk_id = item.chunk.id
            chunk_map[chunk_id] = item.chunk
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + (1.0 / (self.rrf_k + rank + 1))

        # Process sparse results
        for rank, item in enumerate(sparse_results):
            chunk_id = item.chunk.id
            chunk_map[chunk_id] = item.chunk
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + (1.0 / (self.rrf_k + rank + 1))

        sorted_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)

        fused_results: list[RetrievedChunk] = []
        for cid in sorted_ids[:top_k]:
            chunk = chunk_map[cid]
            score = rrf_scores[cid]
            fused_results.append(RetrievedChunk(chunk=chunk, score=score))

        return fused_results
