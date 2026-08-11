from app.models.tutor import (
    IntentResult,
    TutorChatRequest,
    TutorChatResponse,
    TutorIntent,
    TutorState,
)


def test_tutor_models_contracts():
    intent_res = IntentResult(intent=TutorIntent.EXPLAIN, topic_key="self attention")
    assert intent_res.intent == TutorIntent.EXPLAIN
    assert intent_res.topic_key == "self attention"

    req = TutorChatRequest(user_id="u1", session_id="s1", message="Explain self attention")
    assert req.user_id == "u1"
    assert req.message == "Explain self attention"

    state = TutorState(user_id="u1", session_id="s1", user_message="Explain self attention")
    assert state.user_id == "u1"
    assert state.user_message == "Explain self attention"
    assert state.intent is None

    resp = TutorChatResponse(
        response="Self-attention allows sequence representation.",
        action="explain",
        session_id="s1",
    )
    assert resp.action == "explain"
    assert resp.response.startswith("Self-attention")
