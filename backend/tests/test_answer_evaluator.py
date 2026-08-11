import json
from unittest.mock import MagicMock
import pytest
from app.attempts.evaluator import AnswerEvaluator
from app.models.attempt import ErrorType
from app.models.question import Difficulty, Question, QuestionType


@pytest.fixture
def mock_evaluator():
    mock_llm = MagicMock()
    return AnswerEvaluator(llm=mock_llm, numerical_tolerance=0.01)


def test_evaluate_mcq_correct(mock_evaluator):
    q = Question(
        id="q1",
        question_text="What is the capital of France?",
        question_type=QuestionType.MCQ,
        options=["London", "Paris", "Berlin", "Madrid"],
        correct_answer="Paris",
        explanation="Paris is the capital of France.",
        difficulty=Difficulty.EASY,
        source_chunks=["c1"],
    )

    res = mock_evaluator.evaluate(q, "Paris")
    assert res.is_correct is True
    assert res.score == 1.0
    assert res.error_type == ErrorType.NONE

    # Test option letter matching
    res_letter = mock_evaluator.evaluate(q, "B")
    assert res_letter.is_correct is True
    assert res_letter.score == 1.0


def test_evaluate_mcq_incorrect(mock_evaluator):
    q = Question(
        id="q1",
        question_text="What is the capital of France?",
        question_type=QuestionType.MCQ,
        options=["London", "Paris", "Berlin", "Madrid"],
        correct_answer="Paris",
        explanation="Paris is the capital of France.",
        difficulty=Difficulty.EASY,
        source_chunks=["c1"],
    )

    res = mock_evaluator.evaluate(q, "London")
    assert res.is_correct is False
    assert res.score == 0.0
    assert res.error_type == ErrorType.UNKNOWN


def test_evaluate_numerical_exact_and_tolerance(mock_evaluator):
    q = Question(
        id="q_num",
        question_text="What is gravitational acceleration on Earth?",
        question_type=QuestionType.NUMERICAL,
        options=[],
        correct_answer="9.81",
        explanation="Standard gravity is 9.80665 m/s^2.",
        difficulty=Difficulty.EASY,
        source_chunks=["c1"],
    )

    # Exact match
    res1 = mock_evaluator.evaluate(q, "9.81")
    assert res1.is_correct is True
    assert res1.score == 1.0

    # Within tolerance 0.01 (9.805 -> diff 0.005)
    res2 = mock_evaluator.evaluate(q, "9.815")
    assert res2.is_correct is True
    assert res2.score == 1.0

    # Outside tolerance (9.5 -> diff 0.31)
    res3 = mock_evaluator.evaluate(q, "9.5")
    assert res3.is_correct is False
    assert res3.score == 0.0
    assert res3.error_type == ErrorType.CALCULATION


def test_evaluate_numerical_invalid_input(mock_evaluator):
    q = Question(
        id="q_num",
        question_text="Value?",
        question_type=QuestionType.NUMERICAL,
        options=[],
        correct_answer="42",
        explanation="Exp",
        difficulty=Difficulty.EASY,
        source_chunks=["c1"],
    )

    res = mock_evaluator.evaluate(q, "not a number")
    assert res.is_correct is False
    assert res.score == 0.0
    assert "Invalid input" in res.feedback


def test_evaluate_short_answer_mock_llm():
    mock_llm = MagicMock()
    eval_json = json.dumps({
        "is_correct": True,
        "score": 1.0,
        "feedback": "Correct explanation of self-attention.",
        "explanation": "Self-attention computes dynamic weights.",
        "error_type": "none",
    })
    mock_llm.generate.return_value = f"```json\n{eval_json}\n```"

    evaluator = AnswerEvaluator(llm=mock_llm)

    q = Question(
        id="q_sa",
        question_text="What does self-attention do?",
        question_type=QuestionType.SHORT_ANSWER,
        options=[],
        correct_answer="Computes representation of a sequence by attending to different positions.",
        explanation="Self-attention computes inner products.",
        difficulty=Difficulty.MEDIUM,
        source_chunks=["c1"],
    )

    res = evaluator.evaluate(q, "It computes attention weights across tokens in the sequence.")

    assert res.is_correct is True
    assert res.score == 1.0
    assert res.error_type == ErrorType.NONE
    assert "self-attention" in res.feedback.lower()
