import os
import shutil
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
from app.questions.generator import QuestionGenerator
from app.questions.repository import QuestionRepository
from app.questions.service import QuestionService
from app.questions.validator import QuestionValidator
from app.retrieval.service import RetrievalService


@pytest.fixture
def temp_adaptive_env(tmp_path):
    storage_dir = str(tmp_path / "adaptive_test_env")
    yield storage_dir
    if os.path.exists(storage_dir):
        shutil.rmtree(storage_dir)


def test_adaptive_service_new_user_handling(temp_adaptive_env):
    storage_dir = temp_adaptive_env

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

    topic_selector = TopicSelector()
    planner = PracticePlanner()
    mock_q_service = None

    adaptive_service = AdaptiveService(
        learner_service=learner_service,
        topic_selector=topic_selector,
        planner=planner,
        question_service=mock_q_service,
    )

    # New user has no learner states -> must raise ValueError
    with pytest.raises(ValueError, match="No learner history available yet"):
        adaptive_service.get_next_practice("new_user_99")


def test_end_to_end_adaptive_practice_loop(temp_adaptive_env):
    storage_dir = temp_adaptive_env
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

    # Add question to question bank
    q1 = Question(
        id="q_optics_1",
        question_text="What is total internal reflection?",
        question_type=QuestionType.MCQ,
        options=["Option A", "Option B", "Option C", "Option D"],
        correct_answer="Option A",
        explanation="Exp",
        difficulty=Difficulty.MEDIUM,
        topic="Optics",
        source_chunks=["c1"],
    )
    q_repo.save(q1)

    # Submit an incorrect attempt for student
    attempt_service.submit(AttemptRequest(user_id="student_adap", question_id="q_optics_1", answer="Option B"))

    # Wire question service
    retrieval_service = None
    generator = QuestionGenerator(llm=llm)
    validator = QuestionValidator()
    question_service = QuestionService(
        retrieval_service=retrieval_service,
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

    # Generate adaptive practice
    response = adaptive_service.get_next_practice(user_id="student_adap", count=1)

    assert response.plan.topic_key == "optics"
    assert response.plan.count == 1
    assert len(response.questions) == 1
    assert response.questions[0].id == "q_optics_1"
