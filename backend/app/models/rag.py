from pydantic import BaseModel, Field
from app.models.retrieval import RetrievalFilters


class Citation(BaseModel):
    """Source reference for RAG answer grounding."""

    document_id: str
    filename: str
    page_number: int | None = None
    chunk_id: str


class RAGRequest(BaseModel):
    """User query payload with optional metadata filters."""

    question: str = Field(..., min_length=1, description="Question asked by the user")
    filters: RetrievalFilters | None = Field(default=None, description="Optional metadata filters for retrieval")


class RAGResponse(BaseModel):
    """System answer payload with citations."""

    answer: str = Field(..., description="Generated answer grounded in context")
    citations: list[Citation] = Field(default_factory=list, description="Citations used for answer")
