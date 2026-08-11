from datetime import datetime, timezone
from unittest.mock import MagicMock
from app.learners.repository import LearnerRepository
from app.learners.service import LearnerService
from app.models.attempt import ErrorType
from app.models.learner import LearnerState


def test_learner_state_preparation_isolation(tmp_path):
    repo = LearnerRepository(storage_path=str(tmp_path))
    now = datetime.now(timezone.utc)

    # State under Prep A
    state_a = LearnerState(
        user_id="usr_1",
        preparation_id="prep_A",
        topic_key="operating systems",
        attempt_count=5,
        correct_count=4,
        accuracy=0.80,
        recent_accuracy=0.80,
        mastery_score=0.80,
        error_counts={ErrorType.CONCEPTUAL: 1},
        updated_at=now,
    )
    repo.save(state_a)

    # State under Prep B
    state_b = LearnerState(
        user_id="usr_1",
        preparation_id="prep_B",
        topic_key="operating systems",
        attempt_count=1,
        correct_count=0,
        accuracy=0.00,
        recent_accuracy=0.00,
        mastery_score=0.10,
        error_counts={ErrorType.CALCULATION: 1},
        updated_at=now,
    )
    repo.save(state_b)

    # Verify Isolation
    fetched_a = repo.get(user_id="usr_1", topic_key="operating systems", preparation_id="prep_A")
    assert fetched_a is not None
    assert fetched_a.mastery_score == 0.80
    assert fetched_a.preparation_id == "prep_A"

    fetched_b = repo.get(user_id="usr_1", topic_key="operating systems", preparation_id="prep_B")
    assert fetched_b is not None
    assert fetched_b.mastery_score == 0.10
    assert fetched_b.preparation_id == "prep_B"

    # Scoped user query
    preps_a_list = repo.get_by_user("usr_1", preparation_id="prep_A")
    assert len(preps_a_list) == 1
    assert preps_a_list[0].mastery_score == 0.80

    preps_b_list = repo.get_by_user("usr_1", preparation_id="prep_B")
    assert len(preps_b_list) == 1
    assert preps_b_list[0].mastery_score == 0.10
