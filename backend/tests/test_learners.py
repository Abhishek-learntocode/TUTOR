import os
import shutil
import pytest

from app.attempts.evaluator import AnswerEvaluator
from app.attempts.repository import AttemptRepository
from app.attempts.service import AttemptService
from app.config import get_settings
from app.learners.analyzer import PerformanceAnalyzer
from app.learners.repository import LearnerRepository
from app.learners.service import LearnerService
from app.llm.ollama import OllamaLLMProvider
from app.models.attempt import AttemptRequest, ErrorType
from app.models.question import Difficulty, Question, QuestionType
from app.questions.repository import QuestionRepository


@pytest.fixture
def temp_learner_env(tmp_path):
    storage_dir = str(tmp_path / "learner_service_test")
    yield storage_dir
    if os.path.exists(storage_dir):
        shutil.rmtree(storage_dir)


def test_end_to_end_learner_state_update(temp_learner_env):
    storage_dir = temp_learner_env
    settings = get_settings()

    # 1. Component Wiring
    q_repo = QuestionRepository(storage_path=storage_dir)
    att_repo = AttemptRepository(storage_path=storage_dir)
    learner_repo = LearnerRepository(storage_path=storage_dir)
    analyzer = PerformanceAnalyzer(recent_window=10)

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

    # 2. Add question with dynamic topic string
    q1 = Question(
        id="q_topic_1",
        question_text="What is self-attention?",
        question_type=QuestionType.MCQ,
        options=["Option A", "Option B", "Option C", "Option D"],
        correct_answer="Option A",
        explanation="Exp",
        difficulty=Difficulty.MEDIUM,
        topic="Self Attention",
        source_chunks=["c1"],
    )
    q_repo.save(q1)

    # 3. Submit attempts
    attempt_service.submit(AttemptRequest(user_id="student_99", question_id="q_topic_1", answer="Option A"))  # Correct
    attempt_service.submit(AttemptRequest(user_id="student_99", question_id="q_topic_1", answer="Option B"))  # Incorrect
    attempt_service.submit(AttemptRequest(user_id="student_99", question_id="q_topic_1", answer="Option A"))  # Correct

    # 4. Verify learner state auto-update
    states = learner_service.get_state("student_99")
    assert len(states) == 1

    state = states[0]
    assert state.user_id == "student_99"
    assert state.topic_key == "self attention"
    assert state.attempt_count == 3
    assert state.correct_count == 2
    assert state.accuracy == round(2 / 3, 4)
    assert state.error_counts[ErrorType.UNKNOWN] == 1
    assert 0.0 <= state.mastery_score <= 1.0


def test_arbitrary_topics_require_no_code_changes(temp_learner_env):
    """Demonstrate that dynamic topic strings (mechanics, optics, thermodynamics) require no code changes."""
    storage_dir = temp_learner_env
    settings = get_settings()

    q_repo = QuestionRepository(storage_path=storage_dir)
    att_repo = AttemptRepository(storage_path=storage_dir)
    learner_repo = LearnerRepository(storage_path=storage_dir)
    analyzer = PerformanceAnalyzer(recent_window=10)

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

    topics = ["Thermodynamics", "Optics-Physics", "Quantum Mechanics"]

    for idx, topic_name in enumerate(topics):
        q = Question(
            id=f"q_dyn_{idx}",
            question_text=f"Question about {topic_name}",
            question_type=QuestionType.MCQ,
            options=["A", "B", "C", "D"],
            correct_answer="A",
            explanation="Exp",
            difficulty=Difficulty.EASY,
            topic=topic_name,
            source_chunks=["c1"],
        )
        q_repo.save(q)

        # Submit attempt
        attempt_service.submit(AttemptRequest(user_id="student_multi", question_id=q.id, answer="A"))

    states = learner_service.get_state("student_multi")
    assert len(states) == 3
    retrieved_topic_keys = {s.topic_key for s in states}
    assert "thermodynamics" in retrieved_topic_keys
    assert "optics physics" in retrieved_topic_keys
    assert "quantum mechanics" in retrieved_topic_keys
