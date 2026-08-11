import pytest
from unittest.mock import MagicMock
from app.preparations.repository import PreparationRepository
from app.preparations.service import PreparationService


def test_preparation_service_lifecycle(tmp_path):
    repo = PreparationRepository(storage_path=str(tmp_path))
    mock_exam_service = MagicMock()
    mock_exam_service.validate_exam.return_value = True

    service = PreparationService(repository=repo, exam_service=mock_exam_service)

    # 1. Create Exam Preparation
    prep1 = service.create(user_id="u1", name="GATE CSE", preparation_type="exam", exam_key="gate_cse")
    assert prep1.preparation_id.startswith("prep_")
    assert prep1.name == "GATE CSE"
    assert prep1.type == "exam"

    # 2. Create Custom Preparation
    prep2 = service.create(user_id="u1", name="Custom Python Prep", preparation_type="custom")
    assert prep2.type == "custom"
    assert prep2.exam_key is None

    # 3. List Preparations
    preps = service.list_for_user("u1")
    assert len(preps) == 2

    # 4. Get Detail
    fetched = service.get(prep1.preparation_id)
    assert fetched.name == "GATE CSE"

    # 5. Delete Preparation
    service.delete(prep1.preparation_id)
    assert len(service.list_for_user("u1")) == 1


def test_preparation_service_validation(tmp_path):
    repo = PreparationRepository(storage_path=str(tmp_path))
    mock_exam_service = MagicMock()
    mock_exam_service.validate_exam.return_value = False

    service = PreparationService(repository=repo, exam_service=mock_exam_service)

    # Invalid type
    with pytest.raises(ValueError, match="preparation_type must be"):
        service.create(user_id="u1", name="Prep", preparation_type="invalid_type")

    # Invalid exam key
    with pytest.raises(ValueError, match="invalid or not found"):
        service.create(user_id="u1", name="Prep", preparation_type="exam", exam_key="invalid_key")
