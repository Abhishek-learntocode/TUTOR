import logging
import time
from app.embeddings.base import EmbeddingProvider
from app.llm.base import LLMProvider
from app.models.document import Document
from app.models.rag import Citation, RAGRequest, RAGResponse
from app.rag.chunker import Chunker
from app.rag.loader import DocumentLoader
from app.rag.prompt_builder import PromptBuilder
from app.vector_store.base import VectorStore

logger = logging.getLogger(__name__)


class RAGService:
    """Core RAG service orchestrating document ingestion and grounded retrieval QA."""

    def __init__(
        self,
        loader: DocumentLoader,
        chunker: Chunker,
        embeddings: EmbeddingProvider,
        vector_store: VectorStore,
        llm: LLMProvider,
        prompt_builder: PromptBuilder,
        top_k: int = 5,
    ):
        self.loader = loader
        self.chunker = chunker
        self.embeddings = embeddings
        self.vector_store = vector_store
        self.llm = llm
        self.prompt_builder = prompt_builder
        self.top_k = top_k
        self._doc_map: dict[str, Document] = {}

    def ingest(
        self,
        document: Document,
        file_path: str,
    ) -> None:
        """Ingest a document into the RAG pipeline.

        Extracts text, splits into chunks, computes embeddings, and indexes them in vector store.
        """
        logger.info(f"Starting ingestion for document: {document.filename} (ID: {document.id})")
        
        # 1. Load pages
        t0 = time.time()
        pages = self.loader.load_pages(file_path)
        logger.info(f"Document {document.id}: extracted {len(pages)} pages in {time.time() - t0:.2f}s")

        if not pages:
            logger.warning(f"Document {document.id} contained no readable pages.")
            return

        # 2. Chunk document pages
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
        embed_duration = time.time() - t0
        logger.info(f"Document {document.id}: generated {len(embeddings)} embeddings in {embed_duration:.2f}s")

        # 4. Store in vector store
        t0 = time.time()
        self.vector_store.add(chunks, embeddings)
        logger.info(f"Document {document.id}: stored in vector store in {time.time() - t0:.2f}s")

        # Track document mapping
        self._doc_map[document.id] = document
        logger.info(f"Ingestion completed successfully for document {document.id}")

    def query(
        self,
        request: RAGRequest,
    ) -> RAGResponse:
        """Process user query through retrieval and grounded generation."""
        logger.info(f"Processing query: '{request.question}'")

        # 1. Query embedding
        t0 = time.time()
        query_embedding = self.embeddings.embed_query(request.question)
        logger.info(f"Query embedding generated in {time.time() - t0:.2f}s")

        # 2. Vector search
        t0 = time.time()
        retrieved_chunks = self.vector_store.search(query_embedding, top_k=self.top_k)
        retrieval_duration = time.time() - t0
        logger.info(
            f"Vector search completed in {retrieval_duration:.2f}s, retrieved {len(retrieved_chunks)} chunks"
        )
        if retrieved_chunks:
            chunk_ids = [r.chunk.id for r in retrieved_chunks]
            logger.info(f"Retrieved chunk IDs: {chunk_ids}")

        # 3. Build prompt
        prompt = self.prompt_builder.build_rag_prompt(request.question, retrieved_chunks)

        # 4. LLM Generation
        t0 = time.time()
        answer = self.llm.generate(prompt)
        llm_duration = time.time() - t0
        logger.info(f"LLM answer generated in {llm_duration:.2f}s")

        # 5. Build citations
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
