from datetime import datetime, timezone
from app.models.preparation import Preparation, PreparationCreateRequest, PreparationResponse


def test_preparation_models_contracts():
    now = datetime.now(timezone.utc)
    prep = Preparation(
        preparation_id="prep_1",
        user_id="u1",
        name="GATE CSE 2027",
        type="exam",
        exam_key="gate_cse",
        created_at=now,
    )

    assert prep.preparation_id == "prep_1"
    assert prep.name == "GATE CSE 2027"
    assert prep.type == "exam"
    assert prep.exam_key == "gate_cse"

    req = PreparationCreateRequest(user_id="u1", name="UPSC Prep", type="exam", exam_key="gate_cse")
    assert req.user_id == "u1"
    assert req.name == "UPSC Prep"

    resp = PreparationResponse(preparation=prep)
    assert resp.preparation.preparation_id == "prep_1"
