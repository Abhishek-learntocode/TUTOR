from datetime import datetime
from enum import Enum
from pydantic import BaseModel, Field


class ErrorType(str, Enum):
    """Categorization of student errors in question attempts."""

    NONE = "none"
    CONCEPTUAL = "conceptual"
    FACTUAL = "factual"
    CALCULATION = "calculation"
    CARELESS = "careless"
    MISUNDERSTANDING = "misunderstanding"
    UNKNOWN = "unknown"


class EvaluationResult(BaseModel):
    """Result of answer evaluation including score, feedback, explanation, and error classification."""

    is_correct: bool = Field(..., description="True if answer is correct, False otherwise")
    score: float = Field(..., ge=0.0, le=1.0, description="Normalized score between 0.0 and 1.0")
    feedback: str = Field(..., description="Actionable feedback for the student")
    explanation: str = Field(..., description="Grounded explanation of the correct solution")
    error_type: ErrorType = Field(default=ErrorType.NONE, description="Classification of student error")


class Attempt(BaseModel):
    """Persistent contract for a student attempt on a question."""

    id: str = Field(..., description="Unique attempt ID")
    user_id: str = Field(..., description="User ID of the student")
    question_id: str = Field(..., description="ID of the attempted question")
    answer: str = Field(..., description="Student submitted answer string")
    submitted_at: datetime = Field(..., description="Timestamp of submission")
    evaluation: EvaluationResult = Field(..., description="Evaluation result details")


class AttemptRequest(BaseModel):
    """Payload for submitting a question attempt."""

    user_id: str = Field(..., min_length=1, description="User ID submitting the attempt")
    question_id: str = Field(..., min_length=1, description="ID of the target question")
    answer: str = Field(..., description="Student answer payload")


class AttemptResponse(BaseModel):
    """Response payload containing evaluation result and stored attempt contract."""

    attempt: Attempt = Field(..., description="The created attempt object")
