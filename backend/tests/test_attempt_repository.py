import os
import shutil
from datetime import datetime, timezone
import pytest

from app.attempts.repository import AttemptRepository
from app.models.attempt import Attempt, ErrorType, EvaluationResult


@pytest.fixture
def temp_attempt_repo_dir(tmp_path):
    storage_dir = str(tmp_path / "attempts_db")
    yield storage_dir
    if os.path.exists(storage_dir):
        shutil.rmtree(storage_dir)


def test_attempt_repository_save_get_queries(temp_attempt_repo_dir):
    repo = AttemptRepository(storage_path=temp_attempt_repo_dir)

    eval_res = EvaluationResult(
        is_correct=True,
        score=1.0,
        feedback="Correct answer!",
        explanation="Explanation text",
        error_type=ErrorType.NONE,
    )

    attempt1 = Attempt(
        id="att_100",
        user_id="usr_alpha",
        question_id="q_50",
        answer="Paris",
        submitted_at=datetime.now(timezone.utc),
        evaluation=eval_res,
    )

    attempt2 = Attempt(
        id="att_101",
        user_id="usr_alpha",
        question_id="q_51",
        answer="9.81",
        submitted_at=datetime.now(timezone.utc),
        evaluation=eval_res,
    )

    repo.save(attempt1)
    repo.save(attempt2)

    # Test single get
    fetched = repo.get("att_100")
    assert fetched is not None
    assert fetched.id == "att_100"
    assert fetched.user_id == "usr_alpha"
    assert fetched.evaluation.is_correct is True

    # Test get_by_user
    user_attempts = repo.get_by_user("usr_alpha")
    assert len(user_attempts) == 2

    # Test get_by_question
    q_attempts = repo.get_by_question("q_50")
    assert len(q_attempts) == 1
    assert q_attempts[0].id == "att_100"
