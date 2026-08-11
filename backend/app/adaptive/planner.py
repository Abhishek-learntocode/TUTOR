import logging
from app.models.adaptive import PracticePlan
from app.models.attempt import ErrorType
from app.models.learner import LearnerState
from app.models.question import Difficulty

logger = logging.getLogger(__name__)


class PracticePlanner:
    """Convert selected LearnerState into a concrete PracticePlan specifying difficulty, question count, and error focus."""

    def __init__(
        self,
        easy_threshold: float = 0.40,
        medium_threshold: float = 0.70,
        recent_threshold: float = 0.50,
        max_count: int = 20,
    ):
        self.easy_threshold = easy_threshold
        self.medium_threshold = medium_threshold
        self.recent_threshold = recent_threshold
        self.max_count = max_count

    def create_plan(self, learner_state: LearnerState, count: int = 5) -> PracticePlan:
        """Create a deterministic PracticePlan for the target LearnerState."""
        # 1. Clamp question count within safe range [1, max_count]
        clamped_count = max(1, min(self.max_count, count))

        # 2. Determine base difficulty from overall mastery_score
        mastery = learner_state.mastery_score
        if mastery < self.easy_threshold:
            difficulty = Difficulty.EASY
        elif mastery < self.medium_threshold:
            difficulty = Difficulty.MEDIUM
        else:
            difficulty = Difficulty.HARD

        # 3. Adjust difficulty if recent performance is low
        if learner_state.recent_accuracy < self.recent_threshold:
            if difficulty == Difficulty.HARD:
                difficulty = Difficulty.MEDIUM
            elif difficulty == Difficulty.MEDIUM:
                difficulty = Difficulty.EASY

        # 4. Determine focus error type if a dominant error pattern exists
        focus_error_type: ErrorType | None = None
        if learner_state.error_counts:
            # Sort error types by count descending
            sorted_errors = sorted(learner_state.error_counts.items(), key=lambda item: item[1], reverse=True)
            top_error, top_count = sorted_errors[0]
            if top_count >= 2:
                focus_error_type = top_error

        plan = PracticePlan(
            topic_key=learner_state.topic_key,
            difficulty=difficulty,
            count=clamped_count,
            focus_error_type=focus_error_type,
        )

        logger.info(
            f"Created PracticePlan: topic='{plan.topic_key}', difficulty={plan.difficulty.value}, "
            f"count={plan.count}, focus_error={plan.focus_error_type}"
        )

        return plan
