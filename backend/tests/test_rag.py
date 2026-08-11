import os
import shutil
import pytest
from app.models.document import Document
from app.models.rag import RAGRequest
from app.rag.loader import DocumentLoader
from app.rag.chunker import Chunker
from app.rag.prompt_builder import PromptBuilder
from app.rag.service import RAGService
from app.embeddings.ollama import OllamaEmbeddingProvider
from app.vector_store.faiss import FAISSVectorStore
from app.llm.ollama import OllamaLLMProvider
from app.config import get_settings


@pytest.fixture
def temp_environment(tmp_path):
    storage_dir = str(tmp_path / "vector_store")
    sample_file = str(tmp_path / "sample_physics.txt")

    with open(sample_file, "w", encoding="utf-8") as f:
        f.write(
            "Newton's laws of motion are three physical laws that set concepts for classical mechanics. "
            "The first law states that an object at rest remains at rest unless acted upon by a net force. "
            "The second law states F = ma, force equals mass times acceleration. "
            "The third law states that for every action, there is an equal and opposite reaction."
        )

    yield storage_dir, sample_file

    if os.path.exists(storage_dir):
        shutil.rmtree(storage_dir)


def test_prompt_builder_grounding_instructions():
    builder = PromptBuilder()

    prompt = builder.build_rag_prompt("What is Newton's second law?", [])
    assert "Use only information supported by the provided context" in prompt
    assert "say that the uploaded material does not contain enough information" in prompt


@pytest.mark.integration
def test_end_to_end_rag_service(temp_environment):
    storage_dir, sample_file = temp_environment
    settings = get_settings()

    loader = DocumentLoader()
    chunker = Chunker(chunk_size=300, chunk_overlap=50)
    embeddings = OllamaEmbeddingProvider(
        base_url=settings.ollama_base_url,
        model=settings.embedding_model,
    )
    vector_store = FAISSVectorStore(storage_path=storage_dir)
    llm = OllamaLLMProvider(
        base_url=settings.ollama_base_url,
        model=settings.llm_model,
    )
    prompt_builder = PromptBuilder()

    service = RAGService(
        loader=loader,
        chunker=chunker,
        embeddings=embeddings,
        vector_store=vector_store,
        llm=llm,
        prompt_builder=prompt_builder,
        top_k=2,
    )

    doc = Document(id="doc_physics_1", filename="sample_physics.txt", file_type=".txt", title="Physics Notes")

    # Ingest document
    service.ingest(doc, sample_file)

    # Query grounded question
    request = RAGRequest(question="What is Newton's second law?")
    response = service.query(request)

    assert response.answer is not None
    assert len(response.answer) > 0
    assert len(response.citations) > 0
    assert response.citations[0].document_id == "doc_physics_1"
    assert response.citations[0].filename == "sample_physics.txt"

    # Query out-of-domain unanswerable question
    unsupported_req = RAGRequest(question="Who was the first president of India?")
    unsupported_resp = service.query(unsupported_req)

    # Check that LLM indicates insufficient information in uploaded material
    answer_lower = unsupported_resp.answer.lower()
    assert (
        "not contain enough information" in answer_lower
        or "does not contain" in answer_lower
        or "insufficient" in answer_lower
        or "cannot" in answer_lower
        or "no information" in answer_lower
    )
