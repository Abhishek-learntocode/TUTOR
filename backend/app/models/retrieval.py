from pydantic import BaseModel, Field


class RetrievalFilters(BaseModel):
    """Metadata filters to narrow search during retrieval."""

    document_ids: list[str] | None = Field(default=None, description="Optional list of target document IDs")
    page_numbers: list[int] | None = Field(default=None, description="Optional list of target page numbers")
    preparation_id: str | None = Field(default=None, description="Optional target preparation ID context")
