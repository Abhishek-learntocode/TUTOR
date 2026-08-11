import logging
from app.models.attempt import Attempt, ErrorType
from app.models.learner import PerformanceMetrics

logger = logging.getLogger(__name__)


class PerformanceAnalyzer:
    """Analyze student attempt history to derive accuracy, recent performance, error aggregation, and mastery estimates."""

    def __init__(
        self,
        recent_window: int = 10,
        recent_weight: float = 0.6,
        overall_weight: float = 0.4,
    ):
        if recent_window <= 0:
            raise ValueError("recent_window must be greater than 0")
        if abs((recent_weight + overall_weight) - 1.0) > 1e-4:
            raise ValueError("recent_weight and overall_weight must sum to 1.0")

        self.recent_window = recent_window
        self.recent_weight = recent_weight
        self.overall_weight = overall_weight

    def analyze(self, attempts: list[Attempt]) -> PerformanceMetrics:
        """Derive PerformanceMetrics from student attempts list sorted descending by submission time."""
        if not attempts:
            return PerformanceMetrics(
                attempt_count=0,
                correct_count=0,
                accuracy=0.0,
                recent_accuracy=0.0,
                mastery_score=0.0,
                error_counts={},
            )

        attempt_count = len(attempts)
        correct_count = sum(1 for a in attempts if a.evaluation.is_correct)
        accuracy = round(correct_count / attempt_count, 4)

        # Take most recent N attempts (assuming sorted descending by timestamp)
        recent_attempts = attempts[: self.recent_window]
        recent_correct = sum(1 for a in recent_attempts if a.evaluation.is_correct)
        recent_accuracy = round(recent_correct / len(recent_attempts), 4)

        # Volume confidence factor (scales up to 10 attempts for full weight)
        volume_factor = min(1.0, attempt_count / 10.0)
        raw_performance = (self.recent_weight * recent_accuracy) + (self.overall_weight * accuracy)
        mastery_score = max(0.0, min(1.0, round(raw_performance * volume_factor, 4)))

        # Aggregate error counts
        error_counts: dict[ErrorType, int] = {}
        for a in attempts:
            err = a.evaluation.error_type
            if err != ErrorType.NONE:
                error_counts[err] = error_counts.get(err, 0) + 1

        return PerformanceMetrics(
            attempt_count=attempt_count,
            correct_count=correct_count,
            accuracy=accuracy,
            recent_accuracy=recent_accuracy,
            mastery_score=mastery_score,
            error_counts=error_counts,
        )
