import pytest
from app.models.question import Difficulty, Question, QuestionType
from app.questions.validator import QuestionValidator


@pytest.fixture
def validator():
    return QuestionValidator()


def test_valid_mcq_passes(validator):
    q = Question(
        id="q1",
        question_text="What mechanism does Transformer use?",
        question_type=QuestionType.MCQ,
        options=["Self-Attention", "Recurrence", "Convolution", "Pooling"],
        correct_answer="Self-Attention",
        explanation="Transformer relies on self-attention.",
        difficulty=Difficulty.EASY,
        source_chunks=["c1"],
    )

    validated = validator.validate(q)
    assert validated.id == "q1"


def test_mcq_invalid_option_count(validator):
    q = Question(
        id="q2",
        question_text="Invalid options count MCQ",
        question_type=QuestionType.MCQ,
        options=["Opt A", "Opt B"],  # Only 2 options
        correct_answer="Opt A",
        explanation="Exp",
        difficulty=Difficulty.EASY,
        source_chunks=["c1"],
    )

    with pytest.raises(ValueError):
        validator.validate(q)


def test_mcq_answer_not_in_options(validator):
    q = Question(
        id="q3",
        question_text="Answer missing in options MCQ",
        question_type=QuestionType.MCQ,
        options=["Opt A", "Opt B", "Opt C", "Opt D"],
        correct_answer="Opt X",  # Not in options
        explanation="Exp",
        difficulty=Difficulty.EASY,
        source_chunks=["c1"],
    )

    with pytest.raises(ValueError):
        validator.validate(q)


def test_mcq_duplicate_options_rejected(validator):
    q = Question(
        id="q4",
        question_text="Duplicate options MCQ",
        question_type=QuestionType.MCQ,
        options=["Opt A", "Opt A", "Opt C", "Opt D"],
        correct_answer="Opt A",
        explanation="Exp",
        difficulty=Difficulty.EASY,
        source_chunks=["c1"],
    )

    with pytest.raises(ValueError):
        validator.validate(q)


def test_valid_short_answer_passes(validator):
    q = Question(
        id="q5",
        question_text="Explain the purpose of multi-head attention.",
        question_type=QuestionType.SHORT_ANSWER,
        options=[],
        correct_answer="Allows the model to jointly attend to information from different representation subspaces.",
        explanation="Grounding explanation.",
        difficulty=Difficulty.MEDIUM,
        source_chunks=["c1", "c2"],
    )

    validated = validator.validate(q)
    assert validated.id == "q5"


def test_valid_numerical_passes(validator):
    q = Question(
        id="q6",
        question_text="What is the dimension d_k of key vectors in Attention Is All You Need?",
        question_type=QuestionType.NUMERICAL,
        options=[],
        correct_answer="64",
        explanation="d_k = d_model / h = 512 / 8 = 64.",
        difficulty=Difficulty.HARD,
        source_chunks=["c3"],
    )

    validated = validator.validate(q)
    assert validated.id == "q6"
