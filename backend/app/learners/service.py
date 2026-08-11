import logging
from datetime import datetime, timezone
from app.attempts.repository import AttemptRepository
from app.learners.analyzer import PerformanceAnalyzer
from app.learners.repository import LearnerRepository
from app.models.attempt import Attempt
from app.models.learner import LearnerState, normalize_topic
from app.questions.repository import QuestionRepository

logger = logging.getLogger(__name__)


class LearnerService:
    """Application-level coordinator for updating topic performance states and providing learner model profiles."""

    def __init__(
        self,
        attempt_repository: AttemptRepository,
        learner_repository: LearnerRepository,
        analyzer: PerformanceAnalyzer,
        question_repository: QuestionRepository,
    ):
        self.attempt_repository = attempt_repository
        self.learner_repository = learner_repository
        self.analyzer = analyzer
        self.question_repository = question_repository

    def update_from_attempt(self, attempt: Attempt, preparation_id: str | None = None) -> LearnerState | None:
        """Recalculate and update LearnerState for the attempt's target topic."""
        question = self.question_repository.get(attempt.question_id)
        if not question or not question.topic:
            logger.info(f"Attempt '{attempt.id}' has no associated topic; skipping learner state update.")
            return None

        target_topic_key = normalize_topic(question.topic)

        # Retrieve all attempts for this user
        all_user_attempts = self.attempt_repository.get_by_user(attempt.user_id)

        # Filter attempts that correspond to this normalized topic
        topic_attempts: list[Attempt] = []
        question_cache = {attempt.question_id: question}

        for att in all_user_attempts:
            q = question_cache.get(att.question_id)
            if not q:
                q = self.question_repository.get(att.question_id)
                if q:
                    question_cache[att.question_id] = q

            if q and q.topic and normalize_topic(q.topic) == target_topic_key:
                topic_attempts.append(att)

        # Calculate updated metrics
        metrics = self.analyzer.analyze(topic_attempts)

        new_state = LearnerState(
            user_id=attempt.user_id,
            preparation_id=preparation_id,
            topic_key=target_topic_key,
            attempt_count=metrics.attempt_count,
            correct_count=metrics.correct_count,
            accuracy=metrics.accuracy,
            recent_accuracy=metrics.recent_accuracy,
            mastery_score=metrics.mastery_score,
            error_counts=metrics.error_counts,
            updated_at=datetime.now(timezone.utc),
        )

        self.learner_repository.save(new_state)
        logger.info(
            f"Updated LearnerState: user='{new_state.user_id}', prep='{preparation_id}', topic='{target_topic_key}', "
            f"attempts={new_state.attempt_count}, mastery={new_state.mastery_score}"
        )

        return new_state

    def get_state(
        self, user_id: str, topic_key: str | None = None, preparation_id: str | None = None
    ) -> list[LearnerState]:
        """Retrieve topic-level LearnerState records for a given user and optional preparation_id."""
        if topic_key and topic_key.strip():
            norm_key = normalize_topic(topic_key)
            state = self.learner_repository.get(user_id, norm_key, preparation_id=preparation_id)
            return [state] if state else []

        return self.learner_repository.get_by_user(user_id, preparation_id=preparation_id)
