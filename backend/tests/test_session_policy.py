from datetime import datetime, timezone
from app.models.attempt import ErrorType, EvaluationResult
from app.models.session import SessionAction, SessionState, SessionStatus
from app.sessions.policy import SessionPolicy


def create_state(actions_taken: int = 1, max_actions: int = 20, status: SessionStatus = SessionStatus.ACTIVE) -> SessionState:
    now = datetime.now(timezone.utc)
    return SessionState(
        session_id="s1",
        user_id="u1",
        status=status,
        actions_taken=actions_taken,
        max_actions=max_actions,
        started_at=now,
        updated_at=now,
    )


def test_policy_no_evaluation():
    policy = SessionPolicy()
    state = create_state(actions_taken=1)
    assert policy.decide(state, None) == SessionAction.ASK_QUESTION


def test_policy_correct_answer():
    policy = SessionPolicy()
    state = create_state(actions_taken=2)
    eval_corr = EvaluationResult(
        is_correct=True, score=1.0, feedback="fb", explanation="exp", error_type=ErrorType.NONE
    )
    assert policy.decide(state, eval_corr) == SessionAction.ASK_QUESTION


def test_policy_incorrect_answer():
    policy = SessionPolicy()
    state = create_state(actions_taken=2)
    eval_wrong = EvaluationResult(
        is_correct=False, score=0.0, feedback="fb", explanation="exp", error_type=ErrorType.CONCEPTUAL
    )
    assert policy.decide(state, eval_wrong) == SessionAction.EXPLAIN


def test_policy_max_actions_reached():
    policy = SessionPolicy()
    state = create_state(actions_taken=20, max_actions=20)
    eval_corr = EvaluationResult(
        is_correct=True, score=1.0, feedback="fb", explanation="exp", error_type=ErrorType.NONE
    )
    assert policy.decide(state, eval_corr) == SessionAction.COMPLETE


def test_policy_inactive_session():
    policy = SessionPolicy()
    state = create_state(actions_taken=5, max_actions=20, status=SessionStatus.COMPLETED)
    assert policy.decide(state, None) == SessionAction.COMPLETE
