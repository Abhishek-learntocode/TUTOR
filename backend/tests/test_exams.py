from unittest.mock import MagicMock
from fastapi.testclient import TestClient

from app.deps import get_exam_planner, get_exam_service, get_question_service
from app.main import app
from app.models.exam import ExamPracticePlan, ExamProfile, ExamReadiness
from app.models.question import Difficulty, Question, QuestionResponse, QuestionType


def test_exams_api_endpoints():
    mock_exam_service = MagicMock()
    profile = ExamProfile(
        exam_key="gate_cse",
        name="GATE CSE",
        subjects=["os"],
        topic_weights={"operating systems": 1.0},
        question_types=[QuestionType.MCQ],
        difficulty_distribution={Difficulty.MEDIUM: 1.0},
        question_count=65,
        duration_minutes=180,
    )
    mock_exam_service.list_exams.return_value = [profile]
    mock_exam_service.get_exam.return_value = profile

    mock_planner = MagicMock()
    mock_plan = ExamPracticePlan(
        exam_key="gate_cse",
        topic_key="operating systems",
        difficulty=Difficulty.MEDIUM,
        question_count=5,
        priority_score=0.75,
        reason="Priority high",
    )
    mock_planner.create_plan.return_value = mock_plan
    mock_planner.calculate_readiness.return_value = ExamReadiness(
        exam_key="gate_cse",
        readiness_score=0.80,
        coverage=0.90,
        average_mastery=0.75,
        priority_topics=["operating systems"],
    )

    q = Question(
        id="q1",
        question_text="Sample Q",
        question_type=QuestionType.MCQ,
        options=["A", "B", "C", "D"],
        correct_answer="A",
        explanation="Exp",
        difficulty=Difficulty.MEDIUM,
        topic="operating systems",
        source_chunks=["c1"],
    )

    mock_q_service = MagicMock()
    mock_q_service.get_existing.return_value = QuestionResponse(questions=[q])

    app.dependency_overrides[get_exam_service] = lambda: mock_exam_service
    app.dependency_overrides[get_exam_planner] = lambda: mock_planner
    app.dependency_overrides[get_question_service] = lambda: mock_q_service

    client = TestClient(app)

    # 1. GET /exams
    res_list = client.get("/exams")
    assert res_list.status_code == 200
    assert len(res_list.json()) >= 1

    # 2. GET /exams/gate_cse
    res_single = client.get("/exams/gate_cse")
    assert res_single.status_code == 200
    assert res_single.json()["name"] == "GATE CSE"

    # 3. POST /exam/practice
    res_prac = client.post("/exam/practice", json={"user_id": "u1", "exam_key": "gate_cse", "count": 5})
    assert res_prac.status_code == 200
    data_prac = res_prac.json()
    assert data_prac["plan"]["topic_key"] == "operating systems"
    assert len(data_prac["questions"]) >= 1

    # 4. GET /exam/readiness/u1/gate_cse
    res_read = client.get("/exam/readiness/u1/gate_cse")
    assert res_read.status_code == 200
    assert res_read.json()["readiness_score"] == 0.80

    app.dependency_overrides.clear()
