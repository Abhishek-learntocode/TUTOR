from pydantic import BaseModel, Field
from app.models.question import Difficulty, Question, QuestionType


class ExamProfile(BaseModel):
    """Configuration profile defining syllabus topics, weightage, and format for a competitive exam."""

    exam_key: str = Field(..., description="Unique exam string identifier (e.g., 'gate_cse')")
    name: str = Field(..., description="Display name of the competitive exam")
    subjects: list[str] = Field(default_factory=list, description="List of exam subjects")
    topic_weights: dict[str, float] = Field(
        default_factory=dict, description="Syllabus weightage mapped by normalized topic key"
    )
    question_types: list[QuestionType] = Field(
        default_factory=list, description="Permitted question types for this exam"
    )
    difficulty_distribution: dict[Difficulty, float] = Field(
        default_factory=dict, description="Target difficulty ratio distribution"
    )
    question_count: int = Field(default=65, ge=1, description="Standard total questions in exam format")
    duration_minutes: int = Field(default=180, ge=1, description="Standard exam duration in minutes")


class ExamPracticePlan(BaseModel):
    """Exam-aware practice specification combining learner weakness with exam topic weightage."""

    exam_key: str = Field(..., description="Target exam key")
    topic_key: str = Field(..., description="Target normalized topic key")
    difficulty: Difficulty = Field(..., description="Target question difficulty")
    question_count: int = Field(default=5, ge=1, description="Number of practice questions requested")
    question_type: QuestionType | None = Field(default=None, description="Optional question type constraint")
    priority_score: float = Field(..., description="Calculated deterministic priority score")
    reason: str = Field(..., description="Deterministic explanation of why this topic was prioritized")


class ExamPracticeRequest(BaseModel):
    """Payload to request an exam-aware practice session."""

    user_id: str = Field(..., min_length=1, description="Student user ID")
    exam_key: str = Field(..., min_length=1, description="Target exam key")
    count: int = Field(default=5, ge=1, le=20, description="Requested number of questions")


class ExamPracticeResponse(BaseModel):
    """Response payload containing generated exam practice plan and assigned questions."""

    plan: ExamPracticePlan = Field(..., description="Exam practice plan")
    questions: list[Question] = Field(default_factory=list, description="Assigned practice questions")


class MockExamRequest(BaseModel):
    """Payload to generate a mock exam session."""

    user_id: str = Field(..., min_length=1, description="Student user ID")
    exam_key: str = Field(..., min_length=1, description="Target exam key")


class MockExam(BaseModel):
    """Contract for a generated mock exam session."""

    mock_id: str = Field(..., description="Unique mock exam session ID")
    user_id: str = Field(..., description="Student user ID")
    exam_key: str = Field(..., description="Target exam key")
    question_ids: list[str] = Field(default_factory=list, description="List of question IDs included in mock")
    duration_minutes: int = Field(..., description="Configured mock duration in minutes")
    status: str = Field(default="active", description="Status of mock exam session")


class MockExamResult(BaseModel):
    """Assessment result breakdown for a completed mock exam."""

    mock_id: str = Field(..., description="Mock exam ID")
    score: float = Field(..., ge=0.0, le=1.0, description="Overall score ratio")
    correct: int = Field(..., ge=0, description="Count of correct answers")
    incorrect: int = Field(..., ge=0, description="Count of incorrect answers")
    attempted: int = Field(..., ge=0, description="Count of attempted questions")
    total: int = Field(..., ge=1, description="Total questions in mock exam")


class ExamReadiness(BaseModel):
    """Deterministic readiness assessment for a student targeting a specific exam."""

    exam_key: str = Field(..., description="Target exam key")
    readiness_score: float = Field(..., ge=0.0, le=1.0, description="Calculated overall exam readiness score")
    coverage: float = Field(..., ge=0.0, le=1.0, description="Weighted syllabus topic coverage ratio")
    average_mastery: float = Field(..., ge=0.0, le=1.0, description="Average mastery score across syllabus topics")
    priority_topics: list[str] = Field(
        default_factory=list, description="Top high-priority topics needing immediate practice"
    )
