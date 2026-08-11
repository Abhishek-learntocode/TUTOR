import pytest
from app.exams.service import ExamService


def test_exam_service_loading(tmp_path):
    # Create sample JSON file in tmp_path
    profile_json = tmp_path / "test_exam.json"
    profile_json.write_text(
        """{
        "exam_key": "test_exam",
        "name": "Test Exam",
        "subjects": ["physics"],
        "topic_weights": {"optics": 0.5},
        "question_types": ["mcq"],
        "difficulty_distribution": {"easy": 1.0},
        "question_count": 10,
        "duration_minutes": 60
    }""",
        encoding="utf-8",
    )

    service = ExamService(profile_dir=str(tmp_path))
    assert service.validate_exam("test_exam")
    profile = service.get_exam("test_exam")
    assert profile.name == "Test Exam"
    assert "optics" in profile.topic_weights

    exams = service.list_exams()
    assert len(exams) >= 1


def test_exam_service_unknown_exam():
    service = ExamService(profile_dir="./data/exams")
    assert not service.validate_exam("unknown_exam_key")
    with pytest.raises(ValueError, match="was not found"):
        service.get_exam("unknown_exam_key")
