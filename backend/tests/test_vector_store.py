import os
import shutil
import pytest
from app.models.chunk import Chunk
from app.vector_store.faiss import FAISSVectorStore


@pytest.fixture
def temp_vector_store_dir(tmp_path):
    store_dir = str(tmp_path / "test_faiss_store")
    yield store_dir
    if os.path.exists(store_dir):
        shutil.rmtree(store_dir)


def test_faiss_vector_store_add_and_search(temp_vector_store_dir):
    store = FAISSVectorStore(storage_path=temp_vector_store_dir)

    c1 = Chunk(id="c1", document_id="d1", content="Physics content", page_number=1, chunk_index=0)
    c2 = Chunk(id="c2", document_id="d1", content="Chemistry content", page_number=2, chunk_index=1)

    # 3-dimensional dummy embeddings
    v1 = [1.0, 0.0, 0.0]
    v2 = [0.0, 1.0, 0.0]

    store.add([c1, c2], [v1, v2])

    # Search close to v1
    query_vec = [0.9, 0.1, 0.0]
    results = store.search(query_vec, top_k=1)

    assert len(results) == 1
    assert results[0].chunk.id == "c1"
    assert results[0].chunk.content == "Physics content"


def test_faiss_vector_store_persistence(temp_vector_store_dir):
    store = FAISSVectorStore(storage_path=temp_vector_store_dir)
    c1 = Chunk(id="c1", document_id="d1", content="Sample content", page_number=1, chunk_index=0)
    v1 = [0.5, 0.5, 0.5]
    store.add([c1], [v1])

    # Re-instantiate store from same directory
    reloaded_store = FAISSVectorStore(storage_path=temp_vector_store_dir)
    results = reloaded_store.search([0.5, 0.5, 0.5], top_k=1)

    assert len(results) == 1
    assert results[0].chunk.id == "c1"
