from enum import Enum
from pydantic import BaseModel, Field
from app.models.adaptive import PracticePlan
from app.models.attempt import EvaluationResult
from app.models.learner import LearnerState
from app.models.question import Question


class TutorIntent(str, Enum):
    """High-level intent classification of user tutor chat messages."""

    EXPLAIN = "explain"
    PRACTICE = "practice"
    EXAM_PRACTICE = "exam_practice"
    ASK_QUESTION = "ask_question"
    ANSWER_QUESTION = "answer_question"
    PERFORMANCE = "performance"
    GENERAL = "general"


class IntentResult(BaseModel):
    """Structured LLM intent classification result."""

    intent: TutorIntent = Field(..., description="Classified intent enum")
    topic_key: str | None = Field(default=None, description="Extracted target topic if present")


class TutorChatRequest(BaseModel):
    """Request payload for tutor chat agent endpoint."""

    user_id: str = Field(..., min_length=1, description="Student user ID")
    preparation_id: str | None = Field(default=None, description="Optional target preparation ID context")
    session_id: str | None = Field(default=None, description="Optional active session ID")
    message: str = Field(..., min_length=1, description="User text message to tutor")


class TutorChatResponse(BaseModel):
    """Response payload returned by LangGraph agentic tutor."""

    response: str = Field(..., description="Grounded text response generated for student")
    action: str = Field(..., description="Action node executed by graph")
    preparation_id: str | None = Field(default=None, description="Associated preparation ID")
    session_id: str | None = Field(default=None, description="Associated session ID")
    question: Question | None = Field(default=None, description="Question served if action is question or practice")
    evaluation: EvaluationResult | None = Field(
        default=None, description="Evaluation result if action is answer_question"
    )


class TutorState(BaseModel):
    """LangGraph graph state representation for agentic tutor workflow."""

    user_id: str = Field(..., description="Student user ID")
    preparation_id: str | None = Field(default=None, description="Optional target preparation ID context")
    session_id: str | None = Field(default=None, description="Optional active session ID")
    user_message: str = Field(..., description="Incoming user message")

    intent: TutorIntent | None = Field(default=None, description="Classified tutor intent")
    topic_key: str | None = Field(default=None, description="Identified topic key")

    learner_states: list[LearnerState] = Field(
        default_factory=list, description="Retrieved topic learner states for user"
    )

    current_question: Question | None = Field(default=None, description="Current question under consideration")
    last_evaluation: EvaluationResult | None = Field(
        default=None, description="Evaluation of last student attempt"
    )
    practice_plan: PracticePlan | None = Field(
        default=None, description="Adaptive practice plan if generated"
    )

    explanation: str | None = Field(default=None, description="Grounded RAG concept explanation")
    response: str | None = Field(default=None, description="Final response message for user")
    next_action: str | None = Field(default=None, description="Executing node action label")
