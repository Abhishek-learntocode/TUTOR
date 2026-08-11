from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """Represents a searchable piece of a document."""

    id: str = Field(..., description="Unique chunk ID")
    document_id: str = Field(..., description="ID of parent document")
    content: str = Field(..., description="Text content of the chunk")
    page_number: int | None = Field(default=None, description="1-indexed page number")
    chunk_index: int = Field(..., description="Sequential index of chunk within document")


class RetrievedChunk(BaseModel):
    """Represents a retrieved chunk with similarity score."""

    chunk: Chunk
    score: float = Field(..., description="Similarity or distance score")
