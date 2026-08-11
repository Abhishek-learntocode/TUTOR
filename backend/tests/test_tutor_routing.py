import json
from unittest.mock import MagicMock
from app.models.tutor import TutorIntent, TutorState
from app.tutor.graph import TutorGraph


def test_understand_node_json_parsing():
    mock_llm = MagicMock()
    json_payload = json.dumps({"intent": "explain", "topic_key": "transformers"})
    mock_llm.generate.return_value = f"```json\n{json_payload}\n```"

    graph_inst = TutorGraph(
        llm=mock_llm,
        rag_service=MagicMock(),
        question_service=MagicMock(),
        attempt_service=MagicMock(),
        learner_service=MagicMock(),
        adaptive_service=MagicMock(),
        session_service=MagicMock(),
    )

    state = TutorState(user_id="u1", user_message="Explain transformers")
    updated = graph_inst._understand_node(state)

    assert updated["intent"] == TutorIntent.EXPLAIN
    assert updated["topic_key"] == "transformers"


def test_route_by_intent_mapping():
    graph_inst = TutorGraph(
        llm=MagicMock(),
        rag_service=MagicMock(),
        question_service=MagicMock(),
        attempt_service=MagicMock(),
        learner_service=MagicMock(),
        adaptive_service=MagicMock(),
        session_service=MagicMock(),
    )

    s1 = TutorState(user_id="u1", user_message="m", intent=TutorIntent.EXPLAIN)
    assert graph_inst._route_by_intent(s1) == "explain"

    s2 = TutorState(user_id="u1", user_message="m", intent=TutorIntent.PRACTICE)
    assert graph_inst._route_by_intent(s2) == "practice"

    s3 = TutorState(user_id="u1", user_message="m", intent=None)
    assert graph_inst._route_by_intent(s3) == "general"
