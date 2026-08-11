from unittest.mock import MagicMock
from app.exams.mock import MockExamService
from app.models.exam import ExamProfile
from app.models.question import Question, QuestionResponse, QuestionType, Difficulty


def test_mock_exam_creation():
    profile = ExamProfile(
        exam_key="gate_cse",
        name="GATE CSE",
        subjects=["os"],
        topic_weights={"operating systems": 1.0},
        question_types=[QuestionType.MCQ],
        difficulty_distribution={Difficulty.MEDIUM: 1.0},
        question_count=5,
        duration_minutes=180,
    )

    mock_exam_service = MagicMock()
    mock_exam_service.get_exam.return_value = profile

    q = Question(
        id="q_mock_1",
        question_text="OS Mock Q",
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

    service = MockExamService(
        exam_service=mock_exam_service,
        planner=MagicMock(),
        question_service=mock_q_service,
        attempt_service=MagicMock(),
    )

    mock = service.create_mock(user_id="u1", exam_key="gate_cse")

    assert mock.exam_key == "gate_cse"
    assert mock.duration_minutes == 180
    assert "q_mock_1" in mock.question_ids
    assert mock.status == "active"
