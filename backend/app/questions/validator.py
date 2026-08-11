import logging
from app.models.question import Question, QuestionType

logger = logging.getLogger(__name__)


class QuestionValidator:
    """Validate generated exam questions against structural and correctness constraints."""

    def validate(self, question: Question) -> Question:
        """Validate question structure and answer rules. Raises ValueError if invalid."""
        if not self.validate_structure(question):
            raise ValueError(f"Question structure validation failed for question ID '{question.id}'")

        if not self.validate_answer(question):
            raise ValueError(f"Question answer validation failed for question ID '{question.id}'")

        return question

    def validate_structure(self, question: Question) -> bool:
        """Verify essential fields, non-empty text, source chunks, and type-specific option rules."""
        if not question.question_text or not question.question_text.strip():
            logger.warning("Validation failed: question_text is empty")
            return False

        if not question.correct_answer or not question.correct_answer.strip():
            logger.warning("Validation failed: correct_answer is empty")
            return False

        if not question.explanation or not question.explanation.strip():
            logger.warning("Validation failed: explanation is empty")
            return False

        if not question.source_chunks:
            logger.warning("Validation failed: source_chunks is empty")
            return False

        if question.question_type == QuestionType.MCQ:
            return self._validate_mcq_structure(question)
        elif question.question_type in [QuestionType.SHORT_ANSWER, QuestionType.NUMERICAL]:
            return self._validate_non_mcq_structure(question)

        return True

    def validate_answer(self, question: Question) -> bool:
        """Verify that the correct_answer is properly formatted for the question type."""
        if question.question_type == QuestionType.MCQ:
            # Correct answer must match one of the 4 options exactly (or stripped)
            stripped_options = [opt.strip().lower() for opt in question.options]
            stripped_answer = question.correct_answer.strip().lower()
            if stripped_answer not in stripped_options:
                logger.warning(
                    f"MCQ validation failed: correct_answer '{question.correct_answer}' "
                    f"does not match any of the options {question.options}"
                )
                return False
        elif question.question_type == QuestionType.NUMERICAL:
            # Verify correct answer contains at least numbers or numeric expression
            if not any(char.isdigit() for char in question.correct_answer):
                logger.warning(f"Numerical validation failed: '{question.correct_answer}' contains no digits")
                return False

        return True

    def _validate_mcq_structure(self, question: Question) -> bool:
        """Ensure MCQ has exactly 4 unique non-empty options."""
        if len(question.options) != 4:
            logger.warning(f"MCQ structure validation failed: expected 4 options, got {len(question.options)}")
            return False

        stripped_opts = [opt.strip() for opt in question.options]
        if any(not opt for opt in stripped_opts):
            logger.warning("MCQ structure validation failed: one or more options are empty")
            return False

        if len(set(stripped_opts)) != 4:
            logger.warning(f"MCQ structure validation failed: options must be unique, got {question.options}")
            return False

        return True

    def _validate_non_mcq_structure(self, question: Question) -> bool:
        """Ensure short answer and numerical questions do not have mandatory options."""
        # Options should normally be empty for non-MCQ
        return True
