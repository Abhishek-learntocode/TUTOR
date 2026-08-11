import logging
import uuid
from app.attempts.service import AttemptService
from app.exams.planner import ExamPlanner
from app.exams.service import ExamService
from app.models.exam import MockExam, MockExamResult
from app.models.question import QuestionRequest, QuestionType
from app.questions.service import QuestionService

logger = logging.getLogger(__name__)


class MockExamService:
    """Assembles mock exam papers based on configured exam profile topic weightages and format."""

    def __init__(
        self,
        exam_service: ExamService,
        planner: ExamPlanner,
        question_service: QuestionService,
        attempt_service: AttemptService,
    ):
        self.exam_service = exam_service
        self.planner = planner
        self.question_service = question_service
        self.attempt_service = attempt_service
        self._mocks: dict[str, MockExam] = {}

    def create_mock(self, user_id: str, exam_key: str) -> MockExam:
        """Create a new MockExam containing questions matching exam topic weight distribution."""
        profile = self.exam_service.get_exam(exam_key)
        question_ids: list[str] = []

        # Retrieve questions proportional to topic weights
        for topic, weight in profile.topic_weights.items():
            topic_count = max(1, int(round(weight * 5)))  # Scaled sample count for practice mock
            q_resp = self.question_service.get_existing(
                QuestionRequest(topic=topic, question_type=QuestionType.MCQ, count=topic_count)
            )
            for q in q_resp.questions:
                if q.id not in question_ids:
                    question_ids.append(q.id)

        mock_id = f"mock_{uuid.uuid4().hex[:8]}"
        mock = MockExam(
            mock_id=mock_id,
            user_id=user_id,
            exam_key=profile.exam_key,
            question_ids=question_ids,
            duration_minutes=profile.duration_minutes,
            status="active",
        )

        self._mocks[mock_id] = mock
        logger.info(f"Created MockExam '{mock_id}' for user '{user_id}' with {len(question_ids)} questions.")

        return mock
