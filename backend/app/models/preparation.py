from datetime import datetime, timezone
from pydantic import BaseModel, Field


class Preparation(BaseModel):
    """Domain model representing a student's top-level preparation context."""

    preparation_id: str = Field(..., description="Unique preparation ID")
    user_id: str = Field(..., description="Student user ID")
    name: str = Field(..., description="Display name of preparation (e.g. GATE CSE 2027)")
    type: str = Field(..., description="Preparation type: 'exam' or 'custom'")
    exam_key: str | None = Field(default=None, description="Optional target competitive exam key if type is exam")
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Timestamp of preparation creation",
    )


class PreparationCreateRequest(BaseModel):
    """Payload to create a new student preparation context."""

    user_id: str = Field(..., min_length=1, description="Student user ID")
    name: str = Field(..., min_length=1, description="Name of preparation (e.g. GATE CSE 2027)")
    type: str = Field(default="exam", description="Type of preparation: 'exam' or 'custom'")
    exam_key: str | None = Field(default=None, description="Target exam key if type is 'exam'")


class PreparationResponse(BaseModel):
    """Response payload containing a single preparation."""

    preparation: Preparation = Field(..., description="Preparation instance")


class PreparationListResponse(BaseModel):
    """Response payload containing a list of student preparations."""

    preparations: list[Preparation] = Field(default_factory=list, description="List of student preparations")
