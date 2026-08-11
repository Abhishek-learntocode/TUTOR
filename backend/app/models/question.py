from enum import Enum
from pydantic import BaseModel, Field


class QuestionType(str, Enum):
    """Supported question format types."""

    MCQ = "mcq"
    SHORT_ANSWER = "short_answer"
    NUMERICAL = "numerical"


class Difficulty(str, Enum):
    """Question difficulty levels."""

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class Question(BaseModel):
    """Persistent domain contract for an exam question."""

    id: str = Field(..., description="Unique question ID")
    question_text: str = Field(..., description="Main text of the question")
    question_type: QuestionType = Field(..., description="Type of question (mcq, short_answer, numerical)")

    options: list[str] = Field(default_factory=list, description="Answer choices for MCQ")
    correct_answer: str = Field(..., description="The correct answer string")
    explanation: str = Field(..., description="Explanation grounding the correct answer")
    difficulty: Difficulty = Field(..., description="Difficulty level")

    subject: str | None = Field(default=None, description="Optional subject classification")
    topic: str | None = Field(default=None, description="Optional topic classification")

    source_chunks: list[str] = Field(
        default_factory=list, description="Traceable IDs of retrieved source chunks used for generation"
    )


class GeneratedQuestion(BaseModel):
    """Structured response model for parsing LLM generated output."""

    question_text: str
    question_type: QuestionType
    options: list[str] = Field(default_factory=list)
    correct_answer: str
    explanation: str
    difficulty: Difficulty


class QuestionRequest(BaseModel):
    """Payload for requesting practice questions."""

    topic: str | None = Field(default=None, description="Target topic for questions")
    question_type: QuestionType = Field(default=QuestionType.MCQ, description="Requested question type")
    difficulty: Difficulty = Field(default=Difficulty.MEDIUM, description="Requested difficulty")
    count: int = Field(default=1, ge=1, le=10, description="Number of questions to generate")


class QuestionResponse(BaseModel):
    """Response payload containing generated or retrieved questions."""

    questions: list[Question] = Field(default_factory=list)
