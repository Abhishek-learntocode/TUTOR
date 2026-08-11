import logging
import uuid
from datetime import datetime, timezone
from app.attempts.evaluator import AnswerEvaluator
from app.attempts.repository import AttemptRepository
from app.models.attempt import Attempt, AttemptRequest, AttemptResponse
from app.questions.repository import QuestionRepository

logger = logging.getLogger(__name__)


class AttemptService:
    """Application-level coordinator for student answer submission, evaluation, attempt tracking, and learner model updates."""

    def __init__(
        self,
        question_repository: QuestionRepository,
        evaluator: AnswerEvaluator,
        attempt_repository: AttemptRepository,
        learner_service=None,  # Optional LearnerService injection
    ):
        self.question_repository = question_repository
        self.evaluator = evaluator
        self.attempt_repository = attempt_repository
        self.learner_service = learner_service

    def submit(
        self,
        request: AttemptRequest,
    ) -> AttemptResponse:
        """Process student attempt: fetch authoritative Question, evaluate answer, persist, update learner state, and return result."""
        logger.info(f"Processing attempt submission: user='{request.user_id}', question='{request.question_id}'")

        # 1. Fetch authoritative question from bank
        question = self.question_repository.get(request.question_id)
        if not question:
            raise ValueError(f"Question with ID '{request.question_id}' was not found in the question bank.")

        # 2. Evaluate answer
        eval_result = self.evaluator.evaluate(question, request.answer)

        # 3. Create Attempt record
        att_id = f"att_{uuid.uuid4().hex[:8]}"
        attempt = Attempt(
            id=att_id,
            user_id=request.user_id,
            question_id=request.question_id,
            answer=request.answer,
            submitted_at=datetime.now(timezone.utc),
            evaluation=eval_result,
        )

        # 4. Save attempt to repository
        self.attempt_repository.save(attempt)

        # 5. Automatically update learner state if LearnerService is wired
        if self.learner_service:
            try:
                self.learner_service.update_from_attempt(attempt)
            except Exception as e:
                logger.error(f"Failed to update learner state for attempt '{attempt.id}': {e}")

        return AttemptResponse(attempt=attempt)

    def get_attempt(self, attempt_id: str) -> Attempt | None:
        """Fetch attempt details by attempt ID."""
        return self.attempt_repository.get(attempt_id)

    def get_user_attempts(self, user_id: str) -> list[Attempt]:
        """Fetch attempt history for a specific user ID."""
        return self.attempt_repository.get_by_user(user_id)
