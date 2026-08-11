from datetime import datetime, timezone
import pytest
from app.adaptive.topic_selector import TopicSelector
from app.models.attempt import ErrorType
from app.models.learner import LearnerState


def create_mock_learner_state(
    topic_key: str,
    mastery_score: float,
    recent_accuracy: float,
    error_counts: dict[ErrorType, int] = None,
) -> LearnerState:
    return LearnerState(
        user_id="u1",
        topic_key=topic_key,
        attempt_count=10,
        correct_count=int(mastery_score * 10),
        accuracy=mastery_score,
        recent_accuracy=recent_accuracy,
        mastery_score=mastery_score,
        error_counts=error_counts or {},
        updated_at=datetime.now(timezone.utc),
    )


def test_topic_selector_weakest_mastery_selected():
    selector = TopicSelector()

    s_high = create_mock_learner_state("mechanics", mastery_score=0.80, recent_accuracy=0.80)
    s_mid = create_mock_learner_state("thermodynamics", mastery_score=0.60, recent_accuracy=0.60)
    s_low = create_mock_learner_state("optics", mastery_score=0.30, recent_accuracy=0.30)

    selected = selector.select([s_high, s_mid, s_low])
    assert selected is not None
    assert selected.topic_key == "optics"


def test_topic_selector_recent_accuracy_influence():
    # Weights: mastery 0.5, recent 0.3, error 0.2
    selector = TopicSelector(priority_mastery_weight=0.5, priority_recent_weight=0.3, priority_error_weight=0.2)

    # Topic A: high overall mastery (0.80), but sudden drop in recent_accuracy (0.10)
    # weakness = 0.20, recent_weakness = 0.90 -> priority = 0.5*0.2 + 0.3*0.9 = 0.10 + 0.27 = 0.37
    s_a = create_mock_learner_state("topic_a", mastery_score=0.80, recent_accuracy=0.10)

    # Topic B: medium overall mastery (0.65), stable recent_accuracy (0.65)
    # weakness = 0.35, recent_weakness = 0.35 -> priority = 0.5*0.35 + 0.3*0.35 = 0.175 + 0.105 = 0.28
    s_b = create_mock_learner_state("topic_b", mastery_score=0.65, recent_accuracy=0.65)

    selected = selector.select([s_a, s_b])
    assert selected is not None
    assert selected.topic_key == "topic_a"


def test_topic_selector_empty_states_returns_none():
    selector = TopicSelector()
    assert selector.select([]) is None
