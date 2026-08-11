from unittest.mock import MagicMock
from fastapi.testclient import TestClient

from app.deps import get_tutor_graph
from app.main import app
from app.models.tutor import TutorChatResponse


def test_tutor_chat_api_endpoint():
    mock_tutor_graph = MagicMock()
    mock_tutor_graph.invoke.return_value = TutorChatResponse(
        response="Grounded explanation of self-attention.",
        action="explain",
        session_id="sess_123",
    )

    app.dependency_overrides[get_tutor_graph] = lambda: mock_tutor_graph

    client = TestClient(app)

    payload = {
        "user_id": "usr_99",
        "session_id": "sess_123",
        "message": "Explain self attention",
    }

    res = client.post("/tutor/chat", json=payload)
    assert res.status_code == 200
    data = res.json()

    assert data["action"] == "explain"
    assert "self-attention" in data["response"]
    assert data["session_id"] == "sess_123"

    app.dependency_overrides.clear()
