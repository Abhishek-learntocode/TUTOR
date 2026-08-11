import os
import shutil
import pytest
from app.models.question import Difficulty, Question, QuestionType
from app.questions.repository import QuestionRepository


@pytest.fixture
def temp_repo_dir(tmp_path):
    storage_dir = str(tmp_path / "questions_db")
    yield storage_dir
    if os.path.exists(storage_dir):
        shutil.rmtree(storage_dir)


def test_repository_save_get_search(temp_repo_dir):
    repo = QuestionRepository(storage_path=temp_repo_dir)

    q1 = Question(
        id="q1",
        question_text="What is positional encoding?",
        question_type=QuestionType.SHORT_ANSWER,
        options=[],
        correct_answer="Injects positional information into input embeddings.",
        explanation="Explanation text",
        difficulty=Difficulty.MEDIUM,
        topic="Transformer",
        source_chunks=["c1"],
    )

    repo.save(q1)

    fetched = repo.get("q1")
    assert fetched is not None
    assert fetched.id == "q1"
    assert fetched.question_text == "What is positional encoding?"

    search_results = repo.search(topic="Transformer", limit=5)
    assert len(search_results) == 1
    assert search_results[0].id == "q1"


def test_repository_duplicate_detection(temp_repo_dir):
    repo = QuestionRepository(storage_path=temp_repo_dir)

    q1 = Question(
        id="q1",
        question_text="What is Self-Attention Mechanism in Transformers?",
        question_type=QuestionType.SHORT_ANSWER,
        options=[],
        correct_answer="An attention mechanism relating different positions of a single sequence.",
        explanation="Exp",
        difficulty=Difficulty.EASY,
        source_chunks=["c1"],
    )

    repo.save(q1)

    # Check exact and normalized text duplicate detection
    assert repo.exists_similar("What is Self-Attention Mechanism in Transformers?")
    assert repo.exists_similar("what is selfattention mechanism in transformers")
    assert not repo.exists_similar("What is recurrent neural network?")
