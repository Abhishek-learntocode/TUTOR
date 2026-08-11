import os
import shutil
import pytest

from app.attempts.evaluator import AnswerEvaluator
from app.attempts.repository import AttemptRepository
from app.attempts.service import AttemptService
from app.config import get_settings
from app.llm.ollama import OllamaLLMProvider
from app.models.attempt import AttemptRequest, ErrorType
from app.models.question import Difficulty, Question, QuestionType
from app.questions.repository import QuestionRepository


@pytest.fixture
def temp_attempt_env(tmp_path):
    storage_dir = str(tmp_path / "attempt_service_test")
    yield storage_dir
    if os.path.exists(storage_dir):
        shutil.rmtree(storage_dir)


def test_attempt_service_mcq_flow(temp_attempt_env):
    storage_dir = temp_attempt_env
    settings = get_settings()

    q_repo = QuestionRepository(storage_path=storage_dir)
    att_repo = AttemptRepository(storage_path=storage_dir)
    llm = OllamaLLMProvider(base_url=settings.ollama_base_url, model=settings.llm_model)
    evaluator = AnswerEvaluator(llm=llm, numerical_tolerance=settings.numerical_tolerance)

    service = AttemptService(
        question_repository=q_repo,
        evaluator=evaluator,
        attempt_repository=att_repo,
    )

    # 1. Create and save authoritative question
    q = Question(
        id="q_att_mcq_1",
        question_text="Which mechanism replaces recurrence in Transformers?",
        question_type=QuestionType.MCQ,
        options=["Self-Attention", "Convolution", "LSTM", "Pooling"],
        correct_answer="Self-Attention",
        explanation="Self-attention allows parallel sequence processing.",
        difficulty=Difficulty.MEDIUM,
        source_chunks=["c1"],
    )
    q_repo.save(q)

    # 2. Submit correct attempt
    req_correct = AttemptRequest(user_id="student_1", question_id="q_att_mcq_1", answer="Self-Attention")
    resp_correct = service.submit(req_correct)

    att_corr = resp_correct.attempt
    assert att_corr.user_id == "student_1"
    assert att_corr.question_id == "q_att_mcq_1"
    assert att_corr.evaluation.is_correct is True
    assert att_corr.evaluation.score == 1.0
    assert att_corr.evaluation.error_type == ErrorType.NONE

    # 3. Submit incorrect attempt
    req_wrong = AttemptRequest(user_id="student_1", question_id="q_att_mcq_1", answer="Convolution")
    resp_wrong = service.submit(req_wrong)

    att_wrong = resp_wrong.attempt
    assert att_wrong.evaluation.is_correct is False
    assert att_wrong.evaluation.score == 0.0

    # 4. Verify user attempt history
    history = service.get_user_attempts("student_1")
    assert len(history) == 2
