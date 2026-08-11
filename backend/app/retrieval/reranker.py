import re
from app.models.chunk import RetrievedChunk


class Reranker:
    """Lightweight baseline reranker refining fused candidate chunk order using token overlap & relevance weighting."""

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Re-order candidate retrieved chunks for given query."""
        if not candidates:
            return []

        query_tokens = set(re.findall(r"\w+", query.lower()))
        if not query_tokens:
            return candidates[:top_k]

        scored_candidates: list[RetrievedChunk] = []
        for item in candidates:
            chunk_tokens = set(re.findall(r"\w+", item.chunk.content.lower()))
            overlap_count = len(query_tokens.intersection(chunk_tokens))
            overlap_ratio = overlap_count / len(query_tokens)

            # Combined score: RRF base score + keyword overlap boost
            final_score = item.score + (overlap_ratio * 0.5)
            scored_candidates.append(RetrievedChunk(chunk=item.chunk, score=final_score))

        sorted_candidates = sorted(scored_candidates, key=lambda c: c.score, reverse=True)
        return sorted_candidates[:top_k]
