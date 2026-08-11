from datetime import datetime, timezone
from app.models.attempt import (
    Attempt,
    AttemptRequest,
    AttemptResponse,
    ErrorType,
    EvaluationResult,
)


def test_attempt_models_contract():
    eval_result = EvaluationResult(
        is_correct=True,
        score=1.0,
        feedback="Great job!",
        explanation="Self-attention allows parallel representation.",
        error_type=ErrorType.NONE,
    )

    attempt = Attempt(
        id="att_1",
        user_id="usr_100",
        question_id="q_500",
        answer="Self-Attention",
        submitted_at=datetime.now(timezone.utc),
        evaluation=eval_result,
    )

    assert attempt.id == "att_1"
    assert attempt.user_id == "usr_100"
    assert attempt.evaluation.is_correct is True
    assert attempt.evaluation.score == 1.0
    assert attempt.evaluation.error_type == ErrorType.NONE


def test_attempt_request_payload():
    req = AttemptRequest(user_id="user1", question_id="q1", answer="Option A")
    assert req.user_id == "user1"
    assert req.question_id == "q1"
    assert req.answer == "Option A"
