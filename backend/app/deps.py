from functools import lru_cache
from app.config import get_settings
from app.embeddings.ollama import OllamaEmbeddingProvider
from app.llm.ollama import OllamaLLMProvider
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


@lru_cache
def get_rag_service() -> RAGService:
    """Dependency provider for singleton RAGService instance with hybrid retrieval."""
    settings = get_settings()

    loader = DocumentLoader()
    chunker = Chunker(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    embeddings = OllamaEmbeddingProvider(
        base_url=settings.ollama_base_url,
        model=settings.embedding_model,
    )
    vector_store = FAISSVectorStore(
        storage_path=settings.vector_store_path,
    )
    sparse_retriever = SparseRetriever(
        storage_path=settings.vector_store_path,
    )
    dense_retriever = DenseRetriever(
        vector_store=vector_store,
        embeddings=embeddings,
    )
    fusion = ResultFusion(
        rrf_k=settings.rrf_k,
    )
    reranker = Reranker()

    retrieval_service = RetrievalService(
        dense_retriever=dense_retriever,
        sparse_retriever=sparse_retriever,
        fusion=fusion,
        reranker=reranker,
        dense_top_k=settings.dense_top_k,
        sparse_top_k=settings.sparse_top_k,
        rerank_top_k=settings.rerank_top_k,
    )

    llm = OllamaLLMProvider(
        base_url=settings.ollama_base_url,
        model=settings.llm_model,
    )
    prompt_builder = PromptBuilder()

    return RAGService(
        loader=loader,
        chunker=chunker,
        embeddings=embeddings,
        vector_store=vector_store,
        sparse_retriever=sparse_retriever,
        retrieval_service=retrieval_service,
        llm=llm,
        prompt_builder=prompt_builder,
        top_k=settings.retrieval_top_k,
    )
