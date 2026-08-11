from datetime import datetime, timezone
from unittest.mock import MagicMock
from app.exams.planner import ExamPlanner
from app.models.exam import ExamProfile
from app.models.learner import LearnerState
from app.models.question import QuestionType, Difficulty


def test_exam_planner_priority_calculation():
    now = datetime.now(timezone.utc)
    profile = ExamProfile(
        exam_key="test_exam",
        name="Test Exam",
        subjects=["os", "dbms"],
        topic_weights={
            "operating systems": 0.80,  # High importance
            "dbms": 0.20,              # Low importance
        },
        question_types=[QuestionType.MCQ],
        difficulty_distribution={Difficulty.MEDIUM: 1.0},
        question_count=10,
        duration_minutes=60,
    )

    mock_exam_service = MagicMock()
    mock_exam_service.get_exam.return_value = profile

    mock_learner_service = MagicMock()
    # OS: mastery = 0.45 -> weakness = 0.55. Priority = 0.6(0.55) + 0.4(0.80) = 0.33 + 0.32 = 0.65
    # DBMS: mastery = 0.30 -> weakness = 0.70. Priority = 0.6(0.70) + 0.4(0.20) = 0.42 + 0.08 = 0.50
    state_os = LearnerState(user_id="u1", topic_key="operating systems", mastery_score=0.45, recent_accuracy=0.45, updated_at=now)
    state_dbms = LearnerState(user_id="u1", topic_key="dbms", mastery_score=0.30, recent_accuracy=0.30, updated_at=now)
    mock_learner_service.get_state.return_value = [state_os, state_dbms]

    planner = ExamPlanner(
        exam_service=mock_exam_service,
        learner_service=mock_learner_service,
        weakness_weight=0.60,
        importance_weight=0.40,
    )

    plan = planner.create_plan(user_id="u1", exam_key="test_exam", count=5)

    # OS should win despite DBMS having lower mastery!
    assert plan.topic_key == "operating systems"
    assert plan.priority_score == 0.65
    assert "operating systems" in plan.reason


def test_exam_planner_readiness_calculation():
    now = datetime.now(timezone.utc)
    profile = ExamProfile(
        exam_key="test_exam",
        name="Test Exam",
        subjects=["os", "dbms"],
        topic_weights={"operating systems": 0.50, "dbms": 0.50},
        question_types=[QuestionType.MCQ],
        difficulty_distribution={Difficulty.EASY: 1.0},
        question_count=10,
        duration_minutes=60,
    )

    mock_exam_service = MagicMock()
    mock_exam_service.get_exam.return_value = profile

    mock_learner_service = MagicMock()
    state_os = LearnerState(
        user_id="u1", topic_key="operating systems", mastery_score=0.80, attempt_count=5, updated_at=now
    )
    mock_learner_service.get_state.return_value = [state_os]

    planner = ExamPlanner(
        exam_service=mock_exam_service,
        learner_service=mock_learner_service,
    )

    readiness = planner.calculate_readiness(user_id="u1", exam_key="test_exam")

    # Covered 0.50 weight out of 1.0 total -> coverage = 0.50
    # Average mastery = 0.80
    # Score = 0.70(0.80) + 0.30(0.50) = 0.56 + 0.15 = 0.71
    assert readiness.coverage == 0.50
    assert readiness.average_mastery == 0.80
    assert readiness.readiness_score == 0.71
