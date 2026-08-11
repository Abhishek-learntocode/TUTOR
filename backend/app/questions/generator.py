import json
import logging
import re
import uuid
from app.llm.base import LLMProvider
from app.models.chunk import RetrievedChunk
from app.models.question import (
    GeneratedQuestion,
    Question,
    QuestionRequest,
    QuestionType,
)

logger = logging.getLogger(__name__)


class QuestionGenerator:
    """Generate structured exam questions from retrieved study material using LLMProvider."""

    def __init__(self, llm: LLMProvider):
        self.llm = llm

    def generate(
        self,
        context: list[RetrievedChunk],
        request: QuestionRequest,
    ) -> list[Question]:
        """Generate questions grounded in context according to QuestionRequest specifications."""
        if not context:
            logger.warning("No context provided for question generation.")
            return []

        formatted_context_blocks = []
        source_chunk_ids: list[str] = []
        for item in context:
            chunk = item.chunk
            if chunk.id not in source_chunk_ids:
                source_chunk_ids.append(chunk.id)
            formatted_context_blocks.append(f"[Chunk ID: {chunk.id}]\n{chunk.content}")

        context_str = "\n\n".join(formatted_context_blocks)

        prompt = self._build_generation_prompt(request, context_str)
        raw_response = self.llm.generate(prompt)

        generated_items = self._parse_llm_json(raw_response)

        questions: list[Question] = []
        for g_q in generated_items:
            q_id = f"q_{uuid.uuid4().hex[:8]}"
            question = Question(
                id=q_id,
                question_text=g_q.question_text,
                question_type=g_q.question_type,
                options=g_q.options,
                correct_answer=g_q.correct_answer,
                explanation=g_q.explanation,
                difficulty=g_q.difficulty,
                topic=request.topic,
                source_chunks=source_chunk_ids,
            )
            questions.append(question)

        return questions

    def _build_generation_prompt(self, request: QuestionRequest, context_str: str) -> str:
        """Construct prompt enforcing structured JSON question generation."""
        topic_str = f"Topic: {request.topic}\n" if request.topic else ""
        type_instructions = ""

        if request.question_type == QuestionType.MCQ:
            type_instructions = (
                "For MCQs:\n"
                "- Generate exactly four options in the 'options' list.\n"
                "- Only one option must be correct.\n"
                "- The 'correct_answer' field MUST match one of the four options exactly.\n"
                "- Distractors should be plausible and distinct."
            )
        elif request.question_type == QuestionType.SHORT_ANSWER:
            type_instructions = (
                "For short-answer questions:\n"
                "- Set 'options' to an empty list [].\n"
                "- Provide a concise reference answer in 'correct_answer'."
            )
        elif request.question_type == QuestionType.NUMERICAL:
            type_instructions = (
                "For numerical questions:\n"
                "- Set 'options' to an empty list [].\n"
                "- Provide the correct numerical value in 'correct_answer'."
            )

        prompt = (
            "You are an exam question generator.\n"
            "Generate questions ONLY from the provided study material.\n"
            "Do not introduce facts that are not supported by the context.\n\n"
            f"Question Requirements:\n"
            f"Type: {request.question_type.value}\n"
            f"Difficulty: {request.difficulty.value}\n"
            f"{topic_str}"
            f"Count: {request.count}\n\n"
            f"{type_instructions}\n\n"
            "Return your response as a valid JSON array of objects with the following schema:\n"
            "[\n"
            "  {\n"
            '    "question_text": "...",\n'
            f'    "question_type": "{request.question_type.value}",\n'
            '    "options": ["Option A", "Option B", "Option C", "Option D"],\n'
            '    "correct_answer": "Option A",\n'
            '    "explanation": "...",\n'
            f'    "difficulty": "{request.difficulty.value}"\n'
            "  }\n"
            "]\n\n"
            "DO NOT include markdown text outside the JSON array.\n\n"
            f"Study Material Context:\n{context_str}\n\n"
            "JSON Output:"
        )
        return prompt

    def _parse_llm_json(self, raw_text: str) -> list[GeneratedQuestion]:
        """Extract and parse JSON array from raw LLM output into GeneratedQuestion objects."""
        # Find JSON array using regex
        match = re.search(r"\[\s*\{.*\}\s*\]", raw_text, re.DOTALL)
        json_str = match.group(0) if match else raw_text.strip()

        try:
            data = json.loads(json_str)
            if not isinstance(data, list):
                data = [data]

            results: list[GeneratedQuestion] = []
            for item in data:
                try:
                    results.append(GeneratedQuestion.model_validate(item))
                except Exception as e:
                    logger.warning(f"Failed to validate item from LLM JSON: {e}")
            return results
        except Exception as e:
            logger.error(f"Failed to parse LLM JSON response: {e}\nRaw output: {raw_text}")
            return []
