import logging
import time
from app.models.chunk import RetrievedChunk
from app.models.retrieval import RetrievalFilters
from app.retrieval.dense import DenseRetriever
from app.retrieval.sparse import SparseRetriever
from app.retrieval.fusion import ResultFusion
from app.retrieval.reranker import Reranker

logger = logging.getLogger(__name__)


class RetrievalService:
    """Central hybrid retrieval pipeline orchestrating Dense + Sparse (BM25) search, RRF fusion, and Reranking."""

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        sparse_retriever: SparseRetriever,
        fusion: ResultFusion,
        reranker: Reranker,
        dense_top_k: int = 10,
        sparse_top_k: int = 10,
        rerank_top_k: int = 5,
    ):
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.fusion = fusion
        self.reranker = reranker
        self.dense_top_k = dense_top_k
        self.sparse_top_k = sparse_top_k
        self.rerank_top_k = rerank_top_k

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: RetrievalFilters | None = None,
    ) -> list[RetrievedChunk]:
        """Perform hybrid retrieval pipeline: Dense + Sparse -> RRF Fusion -> Rerank."""
        logger.info(f"Retrieval query: '{query}' (top_k={top_k}, filters={filters})")
        t0 = time.time()

        # 1. Dense vector search
        dense_candidates = self.dense_retriever.retrieve(
            query=query,
            top_k=self.dense_top_k,
            filters=filters,
        )

        # 2. Sparse BM25 search
        sparse_candidates = self.sparse_retriever.retrieve(
            query=query,
            top_k=self.sparse_top_k,
            filters=filters,
        )

        # 3. RRF Fusion
        fused_candidates = self.fusion.fuse(
            dense_results=dense_candidates,
            sparse_results=sparse_candidates,
            top_k=max(top_k * 2, self.rerank_top_k),
        )

        # 4. Reranking
        final_results = self.reranker.rerank(
            query=query,
            candidates=fused_candidates,
            top_k=top_k,
        )

        logger.info(
            f"Hybrid retrieval completed in {time.time() - t0:.3f}s: "
            f"dense={len(dense_candidates)}, sparse={len(sparse_candidates)}, "
            f"fused={len(fused_candidates)}, final={len(final_results)}"
        )

        return final_results
