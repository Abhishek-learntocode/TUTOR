from datetime import datetime, timezone
from app.models.attempt import ErrorType
from app.models.learner import LearnerState, normalize_topic


def test_normalize_topic():
    assert normalize_topic("Self Attention") == "self attention"
    assert normalize_topic("self-attention") == "self attention"
    assert normalize_topic(" SELF  ATTENTION ") == "self attention"
    assert normalize_topic("  Mechanics-Kinematics ") == "mechanics kinematics"
    assert normalize_topic("") == "unknown"


def test_learner_state_contract():
    state = LearnerState(
        user_id="u1",
        topic_key="self attention",
        attempt_count=5,
        correct_count=4,
        accuracy=0.8,
        recent_accuracy=0.8,
        mastery_score=0.4,
        error_counts={ErrorType.CALCULATION: 1},
        updated_at=datetime.now(timezone.utc),
    )

    assert state.user_id == "u1"
    assert state.topic_key == "self attention"
    assert state.accuracy == 0.8
    assert state.error_counts[ErrorType.CALCULATION] == 1
