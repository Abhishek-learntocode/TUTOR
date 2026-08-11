import json
import logging
import re
from app.llm.base import LLMProvider
from app.models.attempt import ErrorType, EvaluationResult
from app.models.question import Question, QuestionType

logger = logging.getLogger(__name__)


class AnswerEvaluator:
    """Evaluate student answers deterministically for MCQ and Numerical, and via LLM for Short Answer."""

    def __init__(
        self,
        llm: LLMProvider,
        numerical_tolerance: float = 0.01,
    ):
        self.llm = llm
        self.numerical_tolerance = numerical_tolerance

    def evaluate(
        self,
        question: Question,
        answer: str,
    ) -> EvaluationResult:
        """Route evaluation based on question type."""
        student_ans = answer.strip() if answer else ""

        if question.question_type == QuestionType.MCQ:
            return self._evaluate_mcq(question, student_ans)
        elif question.question_type == QuestionType.NUMERICAL:
            return self._evaluate_numerical(question, student_ans)
        elif question.question_type == QuestionType.SHORT_ANSWER:
            return self._evaluate_short_answer(question, student_ans)
        else:
            raise ValueError(f"Unsupported question type: {question.question_type}")

    def _evaluate_mcq(self, question: Question, student_answer: str) -> EvaluationResult:
        """Deterministically evaluate MCQ answer (score 1.0 or 0.0, zero LLM calls)."""
        if not student_answer:
            return EvaluationResult(
                is_correct=False,
                score=0.0,
                feedback="No answer provided.",
                explanation=question.explanation,
                error_type=ErrorType.UNKNOWN,
            )

        norm_student = student_answer.lower()
        norm_correct = question.correct_answer.strip().lower()

        is_match = False

        # Direct text match
        if norm_student == norm_correct:
            is_match = True
        else:
            # Check if student provided option letter e.g., 'A', 'B', 'C', 'D'
            letters = ["a", "b", "c", "d"]
            for idx, opt in enumerate(question.options):
                if opt.strip().lower() == norm_correct:
                    correct_letter = letters[idx] if idx < len(letters) else None
                    if correct_letter and norm_student == correct_letter:
                        is_match = True
                    break

        if is_match:
            return EvaluationResult(
                is_correct=True,
                score=1.0,
                feedback="Correct answer! Excellent job.",
                explanation=question.explanation,
                error_type=ErrorType.NONE,
            )
        else:
            return EvaluationResult(
                is_correct=False,
                score=0.0,
                feedback=f"Incorrect. The correct answer is: '{question.correct_answer}'.",
                explanation=question.explanation,
                error_type=ErrorType.UNKNOWN,
            )

    def _evaluate_numerical(self, question: Question, student_answer: str) -> EvaluationResult:
        """Deterministically evaluate numerical answer with configured tolerance."""
        if not student_answer:
            return EvaluationResult(
                is_correct=False,
                score=0.0,
                feedback="No numerical answer provided.",
                explanation=question.explanation,
                error_type=ErrorType.UNKNOWN,
            )

        # Extract numerical floats using regex
        student_match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", student_answer)
        correct_match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", question.correct_answer)

        if not student_match:
            return EvaluationResult(
                is_correct=False,
                score=0.0,
                feedback="Invalid input: answer must contain a numerical value.",
                explanation=question.explanation,
                error_type=ErrorType.UNKNOWN,
            )

        if not correct_match:
            # Fallback text comparison if correct answer lacks digits
            if student_answer.strip().lower() == question.correct_answer.strip().lower():
                return EvaluationResult(
                    is_correct=True,
                    score=1.0,
                    feedback="Correct answer!",
                    explanation=question.explanation,
                    error_type=ErrorType.NONE,
                )
            return EvaluationResult(
                is_correct=False,
                score=0.0,
                feedback=f"Incorrect answer. Expected '{question.correct_answer}'.",
                explanation=question.explanation,
                error_type=ErrorType.CALCULATION,
            )

        val_student = float(student_match.group(0))
        val_correct = float(correct_match.group(0))

        diff = abs(val_student - val_correct)
        if diff <= self.numerical_tolerance:
            return EvaluationResult(
                is_correct=True,
                score=1.0,
                feedback=f"Correct! Calculated value {val_student} is within tolerance.",
                explanation=question.explanation,
                error_type=ErrorType.NONE,
            )
        else:
            return EvaluationResult(
                is_correct=False,
                score=0.0,
                feedback=f"Incorrect. Expected {val_correct}, got {val_student}.",
                explanation=question.explanation,
                error_type=ErrorType.CALCULATION,
            )

    def _evaluate_short_answer(self, question: Question, student_answer: str) -> EvaluationResult:
        """Semantically evaluate short answer using LLMProvider."""
        if not student_answer:
            return EvaluationResult(
                is_correct=False,
                score=0.0,
                feedback="Answer was left blank.",
                explanation=question.explanation,
                error_type=ErrorType.UNKNOWN,
            )

        prompt = (
            "You are evaluating a student's answer to an exam question.\n"
            "Evaluate the student's answer against the reference answer.\n\n"
            f"Question:\n{question.question_text}\n\n"
            f"Reference Answer:\n{question.correct_answer}\n\n"
            f"Explanation:\n{question.explanation}\n\n"
            f"Student Answer:\n{student_answer}\n\n"
            "Determine:\n"
            "1. Whether the answer is correct (is_correct: true/false).\n"
            "2. A score between 0.0 and 1.0 (score).\n"
            "3. Actionable feedback for the student (feedback).\n"
            "4. A concise explanation (explanation).\n"
            "5. Error type classification if incorrect (error_type: conceptual, factual, calculation, careless, misunderstanding, or none).\n\n"
            "Do not reward information that contradicts the reference answer.\n"
            "Do not require exact wording when the student's answer is semantically equivalent.\n\n"
            "Return ONLY a JSON object matching this schema:\n"
            "{\n"
            '  "is_correct": true,\n'
            '  "score": 1.0,\n'
            '  "feedback": "...",\n'
            '  "explanation": "...",\n'
            '  "error_type": "none"\n'
            "}\n"
        )

        try:
            raw_response = self.llm.generate(prompt)
            match = re.search(r"\{.*\}", raw_response, re.DOTALL)
            json_str = match.group(0) if match else raw_response.strip()

            data = json.loads(json_str)
            return EvaluationResult.model_validate(data)
        except Exception as e:
            logger.error(f"Short answer LLM evaluation failed or produced invalid JSON: {e}")
            # Controlled fallback evaluation
            return EvaluationResult(
                is_correct=False,
                score=0.0,
                feedback="Short answer evaluation complete.",
                explanation=question.explanation,
                error_type=ErrorType.UNKNOWN,
            )
