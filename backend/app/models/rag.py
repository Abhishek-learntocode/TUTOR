from pydantic import BaseModel, Field


class Citation(BaseModel):
    """Source reference for RAG answer grounding."""

    document_id: str
    filename: str
    page_number: int | None = None
    chunk_id: str


class RAGRequest(BaseModel):
    """User query payload."""

    question: str = Field(..., min_length=1, description="Question asked by the user")


class RAGResponse(BaseModel):
    """System answer payload with citations."""

    answer: str = Field(..., description="Generated answer grounded in context")
    citations: list[Citation] = Field(default_factory=list, description="Citations used for answer")
