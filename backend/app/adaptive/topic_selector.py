import logging
from app.models.learner import LearnerState

logger = logging.getLogger(__name__)


class TopicSelector:
    """Select target topic for adaptive practice using a deterministic priority score policy."""

    def __init__(
        self,
        priority_mastery_weight: float = 0.50,
        priority_recent_weight: float = 0.30,
        priority_error_weight: float = 0.20,
    ):
        weights_sum = priority_mastery_weight + priority_recent_weight + priority_error_weight
        if abs(weights_sum - 1.0) > 1e-4:
            raise ValueError("Priority weights must sum to 1.0")

        self.priority_mastery_weight = priority_mastery_weight
        self.priority_recent_weight = priority_recent_weight
        self.priority_error_weight = priority_error_weight

    def select(self, learner_states: list[LearnerState]) -> LearnerState | None:
        """Select the LearnerState with the highest priority score based on weakness, recent weakness, and error signal."""
        if not learner_states:
            return None

        best_state: LearnerState | None = None
        best_priority = -1.0

        for state in learner_states:
            weakness = 1.0 - state.mastery_score
            recent_weakness = 1.0 - state.recent_accuracy

            total_errors = sum(state.error_counts.values())
            error_signal = min(1.0, total_errors / 5.0)

            priority = (
                (self.priority_mastery_weight * weakness)
                + (self.priority_recent_weight * recent_weakness)
                + (self.priority_error_weight * error_signal)
            )

            logger.debug(
                f"Topic '{state.topic_key}': priority={priority:.4f} "
                f"(mastery={state.mastery_score}, recent_acc={state.recent_accuracy}, errors={total_errors})"
            )

            if priority > best_priority:
                best_priority = priority
                best_state = state

        if best_state:
            logger.info(
                f"Selected target topic '{best_state.topic_key}' with priority {best_priority:.4f} "
                f"(mastery={best_state.mastery_score}, recent_acc={best_state.recent_accuracy})"
            )

        return best_state
