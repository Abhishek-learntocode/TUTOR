import os
import shutil
from pathlib import Path
import pytest

from app.config import get_settings
from app.embeddings.ollama import OllamaEmbeddingProvider
from app.llm.ollama import OllamaLLMProvider
from app.models.document import Document
from app.models.rag import RAGRequest
from app.rag.chunker import Chunker
from app.rag.loader import DocumentLoader
from app.rag.prompt_builder import PromptBuilder
from app.rag.service import RAGService
from app.retrieval.dense import DenseRetriever
from app.retrieval.fusion import ResultFusion
from app.retrieval.reranker import Reranker
from app.retrieval.service import RetrievalService
from app.retrieval.sparse import SparseRetriever
from app.vector_store.faiss import FAISSVectorStore

PDF_PATH = Path(__file__).parent / "fixtures" / "attention_is_all_you_need.pdf"


@pytest.fixture
def temp_environment(tmp_path):
    storage_dir = str(tmp_path / "rag_vector_store")
    yield storage_dir
    if os.path.exists(storage_dir):
        shutil.rmtree(storage_dir)


def test_prompt_builder_grounding_instructions():
    """Verify PromptBuilder includes strict refusal grounding rules."""
    builder = PromptBuilder()
    prompt = builder.build_rag_prompt("What is the Transformer architecture based on?", [])

    assert "Use only information supported by the provided context" in prompt
    assert "say that the uploaded material does not contain enough information" in prompt


@pytest.mark.integration
def test_real_pdf_end_to_end_rag(temp_environment):
    """Integration test: Real attention_is_all_you_need.pdf ingestion -> Hybrid Retrieval -> Ollama generation."""
    assert PDF_PATH.exists(), f"PDF fixture missing at {PDF_PATH}"
    storage_dir = temp_environment
    settings = get_settings()

    loader = DocumentLoader()
    chunker = Chunker(chunk_size=600, chunk_overlap=100)
    embeddings = OllamaEmbeddingProvider(
        base_url=settings.ollama_base_url,
        model=settings.embedding_model,
    )
    vector_store = FAISSVectorStore(storage_path=storage_dir)
    sparse_retriever = SparseRetriever(storage_path=storage_dir)

    dense_retriever = DenseRetriever(vector_store=vector_store, embeddings=embeddings)
    fusion = ResultFusion(rrf_k=60)
    reranker = Reranker()

    retrieval_service = RetrievalService(
        dense_retriever=dense_retriever,
        sparse_retriever=sparse_retriever,
        fusion=fusion,
        reranker=reranker,
        dense_top_k=10,
        sparse_top_k=10,
        rerank_top_k=5,
    )

    llm = OllamaLLMProvider(
        base_url=settings.ollama_base_url,
        model=settings.llm_model,
    )
    prompt_builder = PromptBuilder()

    rag_service = RAGService(
        loader=loader,
        chunker=chunker,
        embeddings=embeddings,
        vector_store=vector_store,
        sparse_retriever=sparse_retriever,
        retrieval_service=retrieval_service,
        llm=llm,
        prompt_builder=prompt_builder,
        top_k=3,
    )

    doc = Document(
        id="doc_attention_paper",
        filename="attention_is_all_you_need.pdf",
        file_type=".pdf",
        title="Attention Is All You Need",
    )

    # 1. Ingest real PDF
    rag_service.ingest(doc, str(PDF_PATH))

    # 2. Query grounded question
    question = "What is the Transformer architecture based on?"
    request = RAGRequest(question=question)
    response = rag_service.query(request)

    assert response.answer is not None
    assert len(response.answer) > 0
    assert len(response.citations) > 0

    # Verify citation page metadata is preserved
    first_citation = response.citations[0]
    assert first_citation.document_id == "doc_attention_paper"
    assert first_citation.filename == "attention_is_all_you_need.pdf"
    assert first_citation.page_number is not None and first_citation.page_number >= 1

    # 3. Out-of-domain refusal test
    unsupported_req = RAGRequest(question="Who was the first president of India?")
    unsupported_resp = rag_service.query(unsupported_req)

    answer_lower = unsupported_resp.answer.lower()
    assert (
        "not contain enough information" in answer_lower
        or "does not contain" in answer_lower
        or "insufficient" in answer_lower
        or "cannot" in answer_lower
        or "no information" in answer_lower
        or "not mentioned" in answer_lower
    )
