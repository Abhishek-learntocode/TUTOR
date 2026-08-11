from datetime import datetime, timezone
import pytest
from app.learners.analyzer import PerformanceAnalyzer
from app.models.attempt import Attempt, ErrorType, EvaluationResult


def create_mock_attempt(att_id: str, is_correct: bool, error_type: ErrorType = ErrorType.NONE) -> Attempt:
    return Attempt(
        id=att_id,
        user_id="u1",
        question_id="q1",
        answer="ans",
        submitted_at=datetime.now(timezone.utc),
        evaluation=EvaluationResult(
            is_correct=is_correct,
            score=1.0 if is_correct else 0.0,
            feedback="fb",
            explanation="exp",
            error_type=error_type if not is_correct else ErrorType.NONE,
        ),
    )


def test_analyzer_zero_attempts():
    analyzer = PerformanceAnalyzer()
    metrics = analyzer.analyze([])

    assert metrics.attempt_count == 0
    assert metrics.correct_count == 0
    assert metrics.accuracy == 0.0
    assert metrics.recent_accuracy == 0.0
    assert metrics.mastery_score == 0.0
    assert metrics.error_counts == {}


def test_analyzer_single_attempt():
    analyzer = PerformanceAnalyzer()
    attempts = [create_mock_attempt("a1", True)]
    metrics = analyzer.analyze(attempts)

    assert metrics.attempt_count == 1
    assert metrics.correct_count == 1
    assert metrics.accuracy == 1.0
    assert metrics.recent_accuracy == 1.0
    # Volume factor for 1 attempt is 0.1 -> mastery = 1.0 * 0.1 = 0.1
    assert metrics.mastery_score == 0.1


def test_analyzer_mixed_attempts_and_errors():
    analyzer = PerformanceAnalyzer(recent_window=5)

    # 10 attempts: 7 correct, 3 incorrect (2 conceptual, 1 calculation)
    attempts = [
        create_mock_attempt("a10", True),
        create_mock_attempt("a9", True),
        create_mock_attempt("a8", False, ErrorType.CONCEPTUAL),
        create_mock_attempt("a7", True),
        create_mock_attempt("a6", True),
        create_mock_attempt("a5", False, ErrorType.CALCULATION),
        create_mock_attempt("a4", True),
        create_mock_attempt("a3", True),
        create_mock_attempt("a2", False, ErrorType.CONCEPTUAL),
        create_mock_attempt("a1", True),
    ]

    metrics = analyzer.analyze(attempts)

    assert metrics.attempt_count == 10
    assert metrics.correct_count == 7
    assert metrics.accuracy == 0.7
    # Recent 5 attempts (a10 to a6): 4 correct -> recent_accuracy = 0.8
    assert metrics.recent_accuracy == 0.8

    # Error aggregation
    assert metrics.error_counts[ErrorType.CONCEPTUAL] == 2
    assert metrics.error_counts[ErrorType.CALCULATION] == 1

    # Bounds check
    assert 0.0 <= metrics.mastery_score <= 1.0
