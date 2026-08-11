import os
import shutil
import pytest
from app.models.chunk import Chunk, RetrievedChunk
from app.models.retrieval import RetrievalFilters
from app.retrieval.dense import DenseRetriever
from app.retrieval.sparse import SparseRetriever
from app.retrieval.fusion import ResultFusion
from app.retrieval.reranker import Reranker
from app.retrieval.evaluator import RetrievalEvaluator
from app.retrieval.service import RetrievalService
from app.vector_store.faiss import FAISSVectorStore


class MockEmbeddings:
    def embed_query(self, text: str) -> list[float]:
        if "transformer" in text.lower():
            return [1.0, 0.0, 0.0]
        return [0.0, 1.0, 0.0]


@pytest.fixture
def temp_retrieval_dir(tmp_path):
    store_dir = str(tmp_path / "retrieval_test_store")
    yield store_dir
    if os.path.exists(store_dir):
        shutil.rmtree(store_dir)


def test_rrf_fusion():
    fusion = ResultFusion(rrf_k=60)

    c1 = Chunk(id="c1", document_id="d1", content="Chunk 1 content", page_number=1, chunk_index=0)
    c2 = Chunk(id="c2", document_id="d1", content="Chunk 2 content", page_number=2, chunk_index=1)
    c3 = Chunk(id="c3", document_id="d1", content="Chunk 3 content", page_number=3, chunk_index=2)

    dense_results = [RetrievedChunk(chunk=c1, score=0.9), RetrievedChunk(chunk=c2, score=0.8)]
    sparse_results = [RetrievedChunk(chunk=c2, score=5.0), RetrievedChunk(chunk=c3, score=4.0)]

    fused = fusion.fuse(dense_results, sparse_results, top_k=3)

    # c2 is present in both lists, so it should rank highest in RRF score
    assert len(fused) == 3
    assert fused[0].chunk.id == "c2"


def test_reranker_reordering():
    reranker = Reranker()

    c1 = Chunk(id="c1", document_id="d1", content="General machine learning overview", page_number=1, chunk_index=0)
    c2 = Chunk(id="c2", document_id="d1", content="Multi-head self-attention mechanism in Transformer", page_number=2, chunk_index=1)

    candidates = [RetrievedChunk(chunk=c1, score=0.5), RetrievedChunk(chunk=c2, score=0.4)]
    query = "self-attention mechanism Transformer"

    reranked = reranker.rerank(query, candidates, top_k=2)

    assert len(reranked) == 2
    assert reranked[0].chunk.id == "c2"


def test_metadata_filtering(temp_retrieval_dir):
    vector_store = FAISSVectorStore(storage_path=temp_retrieval_dir)
    embeddings = MockEmbeddings()
    dense_retriever = DenseRetriever(vector_store, embeddings)

    c1 = Chunk(id="c1", document_id="doc_A", content="Content doc A", page_number=1, chunk_index=0)
    c2 = Chunk(id="c2", document_id="doc_B", content="Content doc B", page_number=5, chunk_index=0)

    vector_store.add([c1, c2], [[1.0, 0.0, 0.0], [0.95, 0.05, 0.0]])

    filters = RetrievalFilters(document_ids=["doc_B"])
    results = dense_retriever.retrieve(query="transformer", top_k=2, filters=filters)

    assert len(results) == 1
    assert results[0].chunk.document_id == "doc_B"


def test_retrieval_evaluator():
    evaluator = RetrievalEvaluator()

    c1 = Chunk(id="c1", document_id="d1", content="C1", page_number=1, chunk_index=0)
    c2 = Chunk(id="c2", document_id="d1", content="C2", page_number=2, chunk_index=1)
    c3 = Chunk(id="c3", document_id="d1", content="C3", page_number=3, chunk_index=2)

    results = [RetrievedChunk(chunk=c1, score=0.9), RetrievedChunk(chunk=c2, score=0.8)]
    expected = {"c2"}

    recall = evaluator.recall_at_k(results, expected, k=2)
    mrr = evaluator.mrr_at_k(results, expected, k=2)

    assert recall == 1.0
    assert mrr == 0.5
