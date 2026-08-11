import os
import shutil
from unittest.mock import MagicMock
import pytest

from app.adaptive.planner import PracticePlanner
from app.adaptive.service import AdaptiveService
from app.adaptive.topic_selector import TopicSelector
from app.attempts.evaluator import AnswerEvaluator
from app.attempts.repository import AttemptRepository
from app.attempts.service import AttemptService
from app.config import get_settings
from app.learners.analyzer import PerformanceAnalyzer
from app.learners.repository import LearnerRepository
from app.learners.service import LearnerService
from app.llm.ollama import OllamaLLMProvider
from app.models.attempt import AttemptRequest
from app.models.question import Difficulty, Question, QuestionType
from app.models.session import SessionAction, SessionStatus
from app.questions.generator import QuestionGenerator
from app.questions.repository import QuestionRepository
from app.questions.service import QuestionService
from app.questions.validator import QuestionValidator
from app.sessions.policy import SessionPolicy
from app.sessions.service import SessionService


@pytest.fixture
def temp_session_env(tmp_path):
    storage_dir = str(tmp_path / "session_test_env")
    yield storage_dir
    if os.path.exists(storage_dir):
        shutil.rmtree(storage_dir)


def test_end_to_end_session_lifecycle(temp_session_env):
    storage_dir = temp_session_env
    settings = get_settings()

    q_repo = QuestionRepository(storage_path=storage_dir)
    att_repo = AttemptRepository(storage_path=storage_dir)
    learner_repo = LearnerRepository(storage_path=storage_dir)
    analyzer = PerformanceAnalyzer()

    learner_service = LearnerService(
        attempt_repository=att_repo,
        learner_repository=learner_repo,
        analyzer=analyzer,
        question_repository=q_repo,
    )

    llm = OllamaLLMProvider(base_url=settings.ollama_base_url, model=settings.llm_model)
    evaluator = AnswerEvaluator(llm=llm, numerical_tolerance=settings.numerical_tolerance)

    attempt_service = AttemptService(
        question_repository=q_repo,
        evaluator=evaluator,
        attempt_repository=att_repo,
        learner_service=learner_service,
    )

    # 1. Add questions to bank
    q1 = Question(
        id="q_sess_1",
        question_text="What is gradient descent?",
        question_type=QuestionType.MCQ,
        options=["Optimization algorithm", "Loss function", "Dataset", "Layer"],
        correct_answer="Optimization algorithm",
        explanation="Gradient descent optimizes parameters.",
        difficulty=Difficulty.MEDIUM,
        topic="Optimization",
        source_chunks=["c1"],
    )
    q2 = Question(
        id="q_sess_2",
        question_text="What is learning rate?",
        question_type=QuestionType.MCQ,
        options=["Step size", "Layer count", "Loss value", "Batch size"],
        correct_answer="Step size",
        explanation="Learning rate controls step size.",
        difficulty=Difficulty.MEDIUM,
        topic="Optimization",
        source_chunks=["c1"],
    )
    q_repo.save(q1)
    q_repo.save(q2)

    # Create initial attempt to populate learner state for user
    attempt_service.submit(AttemptRequest(user_id="student_sess", question_id="q_sess_1", answer="Dataset"))

    # Wire services
    generator = QuestionGenerator(llm=llm)
    validator = QuestionValidator()
    question_service = QuestionService(
        retrieval_service=None,
        generator=generator,
        validator=validator,
        repository=q_repo,
    )

    topic_selector = TopicSelector()
    planner = PracticePlanner()
    adaptive_service = AdaptiveService(
        learner_service=learner_service,
        topic_selector=topic_selector,
        planner=planner,
        question_service=question_service,
    )

    mock_rag_service = MagicMock()
    mock_rag_service.chat.return_value.answer = "Grounded RAG explanation of optimization algorithms."

    policy = SessionPolicy()

    session_service = SessionService(
        adaptive_service=adaptive_service,
        attempt_service=attempt_service,
        rag_service=mock_rag_service,
        policy=policy,
        question_service=question_service,
    )

    # 2. Start session
    start_resp = session_service.start(user_id="student_sess", max_actions=5)
    session_id = start_resp.session.session_id

    assert start_resp.session.status == SessionStatus.ACTIVE
    assert start_resp.action == SessionAction.ASK_QUESTION
    assert start_resp.question is not None

    # 3. Submit CORRECT answer
    ans_correct_resp = session_service.submit_answer(session_id, answer="Optimization algorithm")
    assert ans_correct_resp.evaluation.is_correct is True
    assert ans_correct_resp.session.correct_count == 1
    assert ans_correct_resp.session.current_streak == 1

    # 4. Submit INCORRECT answer -> triggers EXPLAIN action
    ans_wrong_resp = session_service.submit_answer(session_id, answer="Dataset")
    assert ans_wrong_resp.evaluation.is_correct is False
    assert ans_wrong_resp.action == SessionAction.EXPLAIN
    assert ans_wrong_resp.explanation is not None
    assert "Grounded RAG explanation" in ans_wrong_resp.explanation

    # 5. Complete session
    comp_state = session_service.complete(session_id)
    assert comp_state.status == SessionStatus.COMPLETED

    # 6. Verify submitting answer to completed session fails
    with pytest.raises(ValueError, match="is not active"):
        session_service.submit_answer(session_id, answer="Step size")
