from pydantic import BaseModel, Field
from app.models.attempt import ErrorType
from app.models.question import Difficulty, Question


class PracticePlan(BaseModel):
    """Deterministic adaptive plan specifying target topic, difficulty, question count, and error focus."""

    topic_key: str = Field(..., description="Target normalized topic key")
    difficulty: Difficulty = Field(..., description="Target practice difficulty")
    count: int = Field(default=5, ge=1, le=20, description="Number of practice questions requested")
    focus_error_type: ErrorType | None = Field(
        default=None, description="Dominant error type classification to focus on"
    )


class PracticeResponse(BaseModel):
    """Response payload containing generated adaptive plan and practice questions."""

    plan: PracticePlan = Field(..., description="The generated practice plan")
    questions: list[Question] = Field(default_factory=list, description="Assigned practice questions")
