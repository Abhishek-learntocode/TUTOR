import logging
import time
from app.embeddings.base import EmbeddingProvider
from app.llm.base import LLMProvider
from app.models.document import Document
from app.models.rag import Citation, RAGRequest, RAGResponse
from app.rag.chunker import Chunker
from app.rag.loader import DocumentLoader
from app.rag.prompt_builder import PromptBuilder
from app.retrieval.service import RetrievalService
from app.retrieval.sparse import SparseRetriever
from app.vector_store.base import VectorStore

logger = logging.getLogger(__name__)


class RAGService:
    """Core RAG service orchestrating document ingestion and grounded retrieval QA via RetrievalService."""

    def __init__(
        self,
        loader: DocumentLoader,
        chunker: Chunker,
        embeddings: EmbeddingProvider,
        vector_store: VectorStore,
        sparse_retriever: SparseRetriever,
        retrieval_service: RetrievalService,
        llm: LLMProvider,
        prompt_builder: PromptBuilder,
        top_k: int = 5,
    ):
        self.loader = loader
        self.chunker = chunker
        self.embeddings = embeddings
        self.vector_store = vector_store
        self.sparse_retriever = sparse_retriever
        self.retrieval_service = retrieval_service
        self.llm = llm
        self.prompt_builder = prompt_builder
        self.top_k = top_k
        self._doc_map: dict[str, Document] = {}

    def ingest(
        self,
        document: Document,
        file_path: str,
    ) -> None:
        """Ingest a document into the RAG pipeline (FAISS dense + BM25 sparse)."""
        logger.info(f"Starting ingestion for document: {document.filename} (ID: {document.id})")

        # 1. Load pages
        t0 = time.time()
        pages = self.loader.load_pages(file_path)
        logger.info(f"Document {document.id}: extracted {len(pages)} pages in {time.time() - t0:.2f}s")

        if not pages:
            logger.warning(f"Document {document.id} contained no readable pages.")
            return

        # 2. Chunk pages
        t0 = time.time()
        chunks = self.chunker.chunk(document, pages)
        logger.info(f"Document {document.id}: generated {len(chunks)} chunks in {time.time() - t0:.2f}s")

        if not chunks:
            logger.warning(f"Document {document.id} yielded 0 chunks.")
            return

        # 3. Generate embeddings
        t0 = time.time()
        texts = [chunk.content for chunk in chunks]
        embeddings = self.embeddings.embed_documents(texts)
        logger.info(f"Document {document.id}: generated {len(embeddings)} embeddings in {time.time() - t0:.2f}s")

        # 4. Add to Dense VectorStore
        t0 = time.time()
        self.vector_store.add(chunks, embeddings)
        logger.info(f"Document {document.id}: stored in FAISS vector store in {time.time() - t0:.2f}s")

        # 5. Add to Sparse Retriever (BM25)
        t0 = time.time()
        self.sparse_retriever.index(chunks)
        logger.info(f"Document {document.id}: indexed in BM25 sparse retriever in {time.time() - t0:.2f}s")

        # Track document mapping
        self._doc_map[document.id] = document
        logger.info(f"Ingestion completed successfully for document {document.id}")

    def query(
        self,
        request: RAGRequest,
    ) -> RAGResponse:
        """Process user query through hybrid retrieval and grounded generation."""
        logger.info(f"Processing query: '{request.question}'")

        # 1. Perform hybrid retrieval
        t0 = time.time()
        retrieved_chunks = self.retrieval_service.retrieve(
            query=request.question,
            top_k=self.top_k,
            filters=request.filters,
        )
        logger.info(
            f"Retrieval completed in {time.time() - t0:.2f}s, retrieved {len(retrieved_chunks)} chunks"
        )
        if retrieved_chunks:
            chunk_ids = [r.chunk.id for r in retrieved_chunks]
            logger.info(f"Retrieved chunk IDs: {chunk_ids}")

        # 2. Build prompt
        prompt = self.prompt_builder.build_rag_prompt(request.question, retrieved_chunks)

        # 3. LLM Generation
        t0 = time.time()
        answer = self.llm.generate(prompt)
        logger.info(f"LLM answer generated in {time.time() - t0:.2f}s")

        # 4. Build citations
        citations: list[Citation] = []
        seen_chunks = set()
        for retrieved in retrieved_chunks:
            chunk = retrieved.chunk
            if chunk.id not in seen_chunks:
                seen_chunks.add(chunk.id)
                doc = self._doc_map.get(chunk.document_id)
                filename = doc.filename if doc else "unknown_document"
                citations.append(
                    Citation(
                        document_id=chunk.document_id,
                        filename=filename,
                        page_number=chunk.page_number,
                        chunk_id=chunk.id,
                    )
                )

        return RAGResponse(answer=answer, citations=citations)
