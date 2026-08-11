from pydantic import BaseModel, Field


class Document(BaseModel):
    """Represents an uploaded document."""

    id: str = Field(..., description="Unique ID of the document")
    filename: str = Field(..., description="Original filename of the document")
    file_type: str = Field(..., description="MIME type or file extension")
    title: str | None = Field(default=None, description="Optional title of document")
    preparation_id: str | None = Field(default=None, description="Optional target preparation ID context")
