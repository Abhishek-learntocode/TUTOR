from datetime import datetime, timezone
from app.models.attempt import ErrorType, EvaluationResult
from app.models.session import (
    SessionAction,
    SessionResponse,
    SessionState,
    SessionStatus,
)


def test_session_models_contracts():
    now = datetime.now(timezone.utc)
    eval_res = EvaluationResult(
        is_correct=True,
        score=1.0,
        feedback="Correct!",
        explanation="Explanation",
        error_type=ErrorType.NONE,
    )

    state = SessionState(
        session_id="sess_1",
        user_id="user_1",
        status=SessionStatus.ACTIVE,
        current_question_id="q1",
        current_topic="optics",
        question_count=1,
        correct_count=1,
        current_streak=1,
        last_evaluation=eval_res,
        actions_taken=1,
        max_actions=20,
        started_at=now,
        updated_at=now,
    )

    assert state.session_id == "sess_1"
    assert state.status == SessionStatus.ACTIVE
    assert state.correct_count == 1

    resp = SessionResponse(
        session=state,
        action=SessionAction.ASK_QUESTION,
        evaluation=eval_res,
    )

    assert resp.action == SessionAction.ASK_QUESTION
    assert resp.evaluation.is_correct is True
