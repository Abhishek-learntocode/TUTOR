from app.models.exam import (
    ExamPracticePlan,
    ExamProfile,
    ExamReadiness,
    MockExam,
)
from app.models.question import Difficulty, QuestionType


def test_exam_profile_contract():
    profile = ExamProfile(
        exam_key="gate_cse",
        name="GATE CSE",
        subjects=["os", "dbms"],
        topic_weights={"operating systems": 0.3, "dbms": 0.25},
        question_types=[QuestionType.MCQ],
        difficulty_distribution={Difficulty.EASY: 0.2, Difficulty.MEDIUM: 0.8},
        question_count=65,
        duration_minutes=180,
    )
    assert profile.exam_key == "gate_cse"
    assert profile.topic_weights["operating systems"] == 0.3


def test_exam_practice_plan_contract():
    plan = ExamPracticePlan(
        exam_key="gate_cse",
        topic_key="operating systems",
        difficulty=Difficulty.MEDIUM,
        question_count=5,
        priority_score=0.65,
        reason="High importance and high weakness",
    )
    assert plan.exam_key == "gate_cse"
    assert plan.priority_score == 0.65


def test_exam_readiness_contract():
    readiness = ExamReadiness(
        exam_key="gate_cse",
        readiness_score=0.72,
        coverage=0.80,
        average_mastery=0.68,
        priority_topics=["operating systems", "dbms"],
    )
    assert readiness.readiness_score == 0.72
    assert readiness.coverage == 0.80
