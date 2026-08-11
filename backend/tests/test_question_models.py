from app.models.question import Difficulty, Question, QuestionRequest, QuestionType


def test_question_models_instantiation():
    mcq = Question(
        id="q1",
        question_text="What is the key component of Transformer?",
        question_type=QuestionType.MCQ,
        options=["RNN", "CNN", "Self-Attention", "LSTM"],
        correct_answer="Self-Attention",
        explanation="Transformers rely entirely on self-attention mechanisms.",
        difficulty=Difficulty.MEDIUM,
        source_chunks=["c1", "c2"],
    )

    assert mcq.id == "q1"
    assert mcq.question_type == QuestionType.MCQ
    assert len(mcq.options) == 4
    assert mcq.correct_answer in mcq.options
    assert len(mcq.source_chunks) == 2


def test_question_request_defaults():
    req = QuestionRequest(topic="Attention Mechanism")
    assert req.topic == "Attention Mechanism"
    assert req.question_type == QuestionType.MCQ
    assert req.difficulty == Difficulty.MEDIUM
    assert req.count == 1
