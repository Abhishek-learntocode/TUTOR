from datetime import datetime
from enum import Enum
from pydantic import BaseModel, Field
from app.models.attempt import EvaluationResult
from app.models.question import Question


class SessionStatus(str, Enum):
    """Lifecycle status of a tutor session."""

    ACTIVE = "active"
    COMPLETED = "completed"
    ABANDONED = "abandoned"


class SessionAction(str, Enum):
    """Next action decision determined by session policy."""

    ASK_QUESTION = "ask_question"
    EXPLAIN = "explain"
    COMPLETE = "complete"


class SessionState(BaseModel):
    """Persistent contract tracking current tutor session state and progress."""

    session_id: str = Field(..., description="Unique session ID")
    user_id: str = Field(..., description="Student user ID")
    preparation_id: str | None = Field(default=None, description="Optional target preparation ID context")

    status: SessionStatus = Field(default=SessionStatus.ACTIVE, description="Lifecycle status of session")

    current_question_id: str | None = Field(default=None, description="Active question ID")
    current_topic: str | None = Field(default=None, description="Active target topic")

    question_count: int = Field(default=0, ge=0, description="Total questions asked in session")
    correct_count: int = Field(default=0, ge=0, description="Total correct answers in session")
    current_streak: int = Field(default=0, ge=0, description="Consecutive correct answer streak")

    last_evaluation: EvaluationResult | None = Field(
        default=None, description="Evaluation result of last answer"
    )

    actions_taken: int = Field(default=0, ge=0, description="Total actions executed in session")
    max_actions: int = Field(default=20, ge=1, description="Maximum allowed actions before auto-completion")

    started_at: datetime = Field(..., description="Timestamp when session was initialized")
    updated_at: datetime = Field(..., description="Timestamp when session was last updated")


class SessionStartRequest(BaseModel):
    """Request payload to initialize a new tutor study session."""

    user_id: str = Field(..., min_length=1, description="Student user ID starting the session")
    preparation_id: str | None = Field(default=None, description="Optional target preparation ID context")
    max_actions: int = Field(default=20, ge=1, le=50, description="Maximum actions limit for session")


class SessionAnswerRequest(BaseModel):
    """Request payload for submitting an answer to an active session."""

    answer: str = Field(..., description="Student submitted answer string")


class SessionResponse(BaseModel):
    """Response payload containing session state, next action decision, and associated artifacts."""

    session: SessionState = Field(..., description="Current session state")
    action: SessionAction = Field(..., description="Next session action to render")

    question: Question | None = Field(default=None, description="Next practice question if action is ask_question")
    evaluation: EvaluationResult | None = Field(default=None, description="Evaluation of last submitted answer")
    explanation: str | None = Field(default=None, description="Grounded concept explanation if action is explain")
