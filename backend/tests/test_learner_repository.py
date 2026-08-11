import os
import shutil
from datetime import datetime, timezone
import pytest
from app.learners.repository import LearnerRepository
from app.models.attempt import ErrorType
from app.models.learner import LearnerState


@pytest.fixture
def temp_learner_repo_dir(tmp_path):
    storage_dir = str(tmp_path / "learners_db")
    yield storage_dir
    if os.path.exists(storage_dir):
        shutil.rmtree(storage_dir)


def test_learner_repository_save_get_update(temp_learner_repo_dir):
    repo = LearnerRepository(storage_path=temp_learner_repo_dir)

    state1 = LearnerState(
        user_id="user_10",
        topic_key="mechanics",
        attempt_count=5,
        correct_count=3,
        accuracy=0.6,
        recent_accuracy=0.6,
        mastery_score=0.3,
        error_counts={ErrorType.CALCULATION: 2},
        updated_at=datetime.now(timezone.utc),
    )

    repo.save(state1)

    fetched = repo.get("user_10", "mechanics")
    assert fetched is not None
    assert fetched.user_id == "user_10"
    assert fetched.topic_key == "mechanics"
    assert fetched.accuracy == 0.6
    assert fetched.error_counts[ErrorType.CALCULATION] == 2

    # Update state for same (user_id, topic_key)
    state1_updated = LearnerState(
        user_id="user_10",
        topic_key="mechanics",
        attempt_count=6,
        correct_count=4,
        accuracy=0.6667,
        recent_accuracy=0.8,
        mastery_score=0.4,
        error_counts={ErrorType.CALCULATION: 2},
        updated_at=datetime.now(timezone.utc),
    )

    repo.save(state1_updated)
    re_fetched = repo.get("user_10", "mechanics")
    assert re_fetched is not None
    assert re_fetched.attempt_count == 6
    assert re_fetched.mastery_score == 0.4


def test_learner_repository_multiple_topics(temp_learner_repo_dir):
    repo = LearnerRepository(storage_path=temp_learner_repo_dir)

    s1 = LearnerState(
        user_id="user_20",
        topic_key="optics",
        attempt_count=2,
        correct_count=2,
        accuracy=1.0,
        recent_accuracy=1.0,
        mastery_score=0.2,
        updated_at=datetime.now(timezone.utc),
    )
    s2 = LearnerState(
        user_id="user_20",
        topic_key="thermodynamics",
        attempt_count=4,
        correct_count=3,
        accuracy=0.75,
        recent_accuracy=0.75,
        mastery_score=0.3,
        updated_at=datetime.now(timezone.utc),
    )

    repo.save(s1)
    repo.save(s2)

    user_states = repo.get_by_user("user_20")
    assert len(user_states) == 2
    topic_keys = {s.topic_key for s in user_states}
    assert "optics" in topic_keys
    assert "thermodynamics" in topic_keys
