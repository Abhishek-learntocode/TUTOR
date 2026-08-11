from datetime import datetime
from pydantic import BaseModel, Field
from app.models.attempt import ErrorType


def normalize_topic(topic: str) -> str:
    """Normalize topic string into consistent lowercase topic_key."""
    if not topic or not topic.strip():
        return "unknown"
    return " ".join(topic.strip().lower().replace("-", " ").split())


class PerformanceMetrics(BaseModel):
    """Calculated metric breakdown derived from student attempts."""

    attempt_count: int = Field(default=0, ge=0, description="Total number of attempts on this topic")
    correct_count: int = Field(default=0, ge=0, description="Total correct attempts on this topic")
    accuracy: float = Field(default=0.0, ge=0.0, le=1.0, description="Overall accuracy ratio")
    recent_accuracy: float = Field(default=0.0, ge=0.0, le=1.0, description="Accuracy in recent attempt window")
    mastery_score: float = Field(default=0.0, ge=0.0, le=1.0, description="Performance-based mastery estimate")
    error_counts: dict[ErrorType, int] = Field(
        default_factory=dict, description="Aggregated error counts by ErrorType"
    )


class LearnerState(BaseModel):
    """Persistent contract for a student's topic-level performance and mastery state."""

    user_id: str = Field(..., description="Student user ID")
    preparation_id: str | None = Field(default=None, description="Optional target preparation ID context")
    topic_key: str = Field(..., description="Normalized topic string key")

    attempt_count: int = Field(default=0, ge=0, description="Total attempts for this topic")
    correct_count: int = Field(default=0, ge=0, description="Total correct attempts for this topic")

    accuracy: float = Field(default=0.0, ge=0.0, le=1.0, description="Overall historical accuracy")
    recent_accuracy: float = Field(default=0.0, ge=0.0, le=1.0, description="Recent window accuracy")

    mastery_score: float = Field(default=0.0, ge=0.0, le=1.0, description="Mastery score estimate")

    error_counts: dict[ErrorType, int] = Field(
        default_factory=dict, description="Counts of errors by error type"
    )

    updated_at: datetime = Field(..., description="Timestamp of last learner state update")


class LearnerStateResponse(BaseModel):
    """API response payload returning learner state records."""

    states: list[LearnerState] = Field(default_factory=list, description="List of topic learner states")
