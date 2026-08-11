import os
import shutil
from pathlib import Path
import pytest

from app.config import get_settings
from app.embeddings.ollama import OllamaEmbeddingProvider
from app.llm.ollama import OllamaLLMProvider
from app.models.document import Document
from app.models.question import Difficulty, QuestionRequest, QuestionType
from app.questions.generator import QuestionGenerator
from app.questions.repository import QuestionRepository
from app.questions.service import QuestionService
from app.questions.validator import QuestionValidator
from app.rag.chunker import Chunker
from app.rag.loader import DocumentLoader
from app.retrieval.dense import DenseRetriever
from app.retrieval.fusion import ResultFusion
from app.retrieval.reranker import Reranker
from app.retrieval.service import RetrievalService
from app.retrieval.sparse import SparseRetriever
from app.vector_store.faiss import FAISSVectorStore

PDF_PATH = Path(__file__).parent / "fixtures" / "attention_is_all_you_need.pdf"


@pytest.fixture
def temp_environment(tmp_path):
    storage_dir = str(tmp_path / "question_test_store")
    yield storage_dir
    if os.path.exists(storage_dir):
        shutil.rmtree(storage_dir)


@pytest.mark.integration
def test_real_pdf_question_generation_integration(temp_environment):
    """Integration test: Real attention_is_all_you_need.pdf ingestion -> Hybrid Retrieval -> Question Generation."""
    assert PDF_PATH.exists(), f"PDF fixture missing at {PDF_PATH}"
    storage_dir = temp_environment
    settings = get_settings()

    # 1. Pipeline Setup
    loader = DocumentLoader()
    chunker = Chunker(chunk_size=600, chunk_overlap=100)
    embeddings = OllamaEmbeddingProvider(
        base_url=settings.ollama_base_url,
        model=settings.embedding_model,
    )
    vector_store = FAISSVectorStore(storage_path=storage_dir)
    sparse_retriever = SparseRetriever(storage_path=storage_dir)

    dense_retriever = DenseRetriever(vector_store=vector_store, embeddings=embeddings)
    fusion = ResultFusion(rrf_k=settings.rrf_k)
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

    generator = QuestionGenerator(llm=llm)
    validator = QuestionValidator()
    repository = QuestionRepository(storage_path=storage_dir)

    question_service = QuestionService(
        retrieval_service=retrieval_service,
        generator=generator,
        validator=validator,
        repository=repository,
    )

    # 2. Ingest real PDF
    doc = Document(
        id="doc_attention_questions",
        filename="attention_is_all_you_need.pdf",
        file_type=".pdf",
        title="Attention Is All You Need",
    )
    pages = loader.load_pages(str(PDF_PATH))
    chunks = chunker.chunk(doc, pages)
    texts = [c.content for c in chunks]
    embeds = embeddings.embed_documents(texts)
    vector_store.add(chunks, embeds)
    sparse_retriever.index(chunks)

    # 3. Request Question Generation
    req = QuestionRequest(
        topic="self-attention mechanism",
        question_type=QuestionType.MCQ,
        difficulty=Difficulty.MEDIUM,
        count=1,
    )

    response = question_service.generate(req)

    assert response.questions, "Should generate at least one valid question"
    q = response.questions[0]

    assert q.id is not None
    assert q.question_text.strip()
    assert q.question_type == QuestionType.MCQ
    assert len(q.options) == 4
    assert q.correct_answer in q.options
    assert q.source_chunks, "Question must have traceable source_chunks IDs"

    # Verify validated & stored in repository database
    stored_q = repository.get(q.id)
    assert stored_q is not None
    assert stored_q.id == q.id
