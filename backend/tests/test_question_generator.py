import json
from unittest.mock import MagicMock
from app.models.chunk import Chunk, RetrievedChunk
from app.models.question import Difficulty, QuestionRequest, QuestionType
from app.questions.generator import QuestionGenerator


def test_question_generator_mock():
    mock_llm = MagicMock()
    mock_llm_json = json.dumps([
        {
            "question_text": "What is the primary mechanism of the Transformer?",
            "question_type": "mcq",
            "options": ["Self-Attention", "Recurrence", "Convolution", "LSTM"],
            "correct_answer": "Self-Attention",
            "explanation": "Transformer relies solely on self-attention mechanisms.",
            "difficulty": "medium",
        }
    ])
    mock_llm.generate.return_value = f"```json\n{mock_llm_json}\n```"

    generator = QuestionGenerator(llm=mock_llm)

    chunk1 = Chunk(id="chunk_10", document_id="doc1", content="Transformer relies entirely on self-attention", page_number=1, chunk_index=0)
    context = [RetrievedChunk(chunk=chunk1, score=0.9)]

    request = QuestionRequest(topic="Transformer", question_type=QuestionType.MCQ, difficulty=Difficulty.MEDIUM, count=1)

    questions = generator.generate(context, request)

    assert len(questions) == 1
    q = questions[0]
    assert q.question_text == "What is the primary mechanism of the Transformer?"
    assert q.question_type == QuestionType.MCQ
    assert len(q.options) == 4
    assert q.correct_answer == "Self-Attention"
    assert q.source_chunks == ["chunk_10"]
