from app.models.chunk import RetrievedChunk


class RetrievalEvaluator:
    """Lightweight evaluator for calculating recall@k and MRR across retrieval strategies."""

    def recall_at_k(
        self,
        results: list[RetrievedChunk],
        expected_chunk_ids: set[str],
        k: int,
    ) -> float:
        """Compute Recall@K metric."""
        if not expected_chunk_ids:
            return 0.0
        top_k_ids = {item.chunk.id for item in results[:k]}
        hits = len(top_k_ids.intersection(expected_chunk_ids))
        return hits / len(expected_chunk_ids)

    def mrr_at_k(
        self,
        results: list[RetrievedChunk],
        expected_chunk_ids: set[str],
        k: int,
    ) -> float:
        """Compute Mean Reciprocal Rank (MRR) at K."""
        if not expected_chunk_ids or not results:
            return 0.0
        for rank, item in enumerate(results[:k], start=1):
            if item.chunk.id in expected_chunk_ids:
                return 1.0 / rank
        return 0.0
