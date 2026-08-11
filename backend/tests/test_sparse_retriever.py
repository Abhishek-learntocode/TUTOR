import os
import shutil
import pytest
from app.models.chunk import Chunk
from app.retrieval.sparse import SparseRetriever


@pytest.fixture
def temp_sparse_dir(tmp_path):
    store_dir = str(tmp_path / "test_bm25_store")
    yield store_dir
    if os.path.exists(store_dir):
        shutil.rmtree(store_dir)


def test_sparse_retriever_indexing_and_search(temp_sparse_dir):
    retriever = SparseRetriever(storage_path=temp_sparse_dir)

    c1 = Chunk(id="c1", document_id="d1", content="Transformer architecture self-attention mechanism", page_number=1, chunk_index=0)
    c2 = Chunk(id="c2", document_id="d1", content="Recurrent neural networks sequence modeling", page_number=2, chunk_index=1)

    retriever.index([c1, c2])

    results = retriever.retrieve("Transformer self-attention", top_k=1)
    assert len(results) == 1
    assert results[0].chunk.id == "c1"
    assert "Transformer" in results[0].chunk.content


def test_sparse_retriever_persistence(temp_sparse_dir):
    retriever = SparseRetriever(storage_path=temp_sparse_dir)
    c1 = Chunk(id="c1", document_id="d1", content="Positional encoding in Transformer models", page_number=3, chunk_index=0)
    retriever.index([c1])

    # Re-instantiate from storage
    reloaded = SparseRetriever(storage_path=temp_sparse_dir)
    results = reloaded.retrieve("Positional encoding", top_k=1)

    assert len(results) == 1
    assert results[0].chunk.id == "c1"
