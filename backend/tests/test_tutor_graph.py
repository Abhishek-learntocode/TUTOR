import json
from unittest.mock import MagicMock
from app.models.adaptive import PracticePlan, PracticeResponse
from app.models.attempt import ErrorType, EvaluationResult
from app.models.question import Difficulty, Question, QuestionType
from app.models.tutor import TutorIntent, TutorState
from app.tutor.graph import TutorGraph


def test_explain_node_delegation():
    mock_rag = MagicMock()
    mock_rag.chat.return_value.answer = "Grounded RAG explanation of attention."

    graph_inst = TutorGraph(
        llm=MagicMock(),
        rag_service=mock_rag,
        question_service=MagicMock(),
        attempt_service=MagicMock(),
        learner_service=MagicMock(),
        adaptive_service=MagicMock(),
        session_service=MagicMock(),
    )

    state = TutorState(user_id="u1", user_message="Explain attention", topic_key="attention")
    res = graph_inst._explain_node(state)

    assert "Grounded RAG explanation" in res["response"]
    assert res["next_action"] == "explain"
    mock_rag.chat.assert_called_once()


def test_practice_node_delegation():
    mock_adap = MagicMock()
    q = Question(
        id="q1",
        question_text="Sample Q",
        question_type=QuestionType.MCQ,
        options=["A", "B", "C", "D"],
        correct_answer="A",
        explanation="Exp",
        difficulty=Difficulty.EASY,
        topic="optics",
        source_chunks=["c1"],
    )
    plan = PracticePlan(topic_key="optics", difficulty=Difficulty.EASY, count=1)
    mock_adap.get_next_practice.return_value = PracticeResponse(plan=plan, questions=[q])

    graph_inst = TutorGraph(
        llm=MagicMock(),
        rag_service=MagicMock(),
        question_service=MagicMock(),
        attempt_service=MagicMock(),
        learner_service=MagicMock(),
        adaptive_service=mock_adap,
        session_service=MagicMock(),
    )

    state = TutorState(user_id="u1", user_message="Give practice")
    res = graph_inst._practice_node(state)

    assert "Sample Q" in res["response"]
    assert res["next_action"] == "practice"
    mock_adap.get_next_practice.assert_called_once_with(user_id="u1", count=1)


def test_end_to_end_graph_invocation_mocked():
    mock_llm = MagicMock()
    # Mock understand node returning EXPLAIN intent
    mock_llm.generate.return_value = json.dumps({"intent": "explain", "topic_key": "optics"})

    mock_rag = MagicMock()
    mock_rag.chat.return_value.answer = "Grounded optics explanation."

    graph_inst = TutorGraph(
        llm=mock_llm,
        rag_service=mock_rag,
        question_service=MagicMock(),
        attempt_service=MagicMock(),
        learner_service=MagicMock(),
        adaptive_service=MagicMock(),
        session_service=MagicMock(),
    )

    resp = graph_inst.invoke(user_id="usr_test", message="Explain optics")

    assert resp.action == "explain"
    assert "Grounded optics explanation" in resp.response
