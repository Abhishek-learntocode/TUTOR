import logging
from app.models.question import Question, QuestionRequest, QuestionResponse
from app.questions.generator import QuestionGenerator
from app.questions.repository import QuestionRepository
from app.questions.validator import QuestionValidator
from app.retrieval.service import RetrievalService

logger = logging.getLogger(__name__)


class QuestionService:
    """Application-level coordinator for exam question generation, validation, and bank persistence."""

    def __init__(
        self,
        retrieval_service: RetrievalService,
        generator: QuestionGenerator,
        validator: QuestionValidator,
        repository: QuestionRepository,
    ):
        self.retrieval_service = retrieval_service
        self.generator = generator
        self.validator = validator
        self.repository = repository

    def generate(
        self,
        request: QuestionRequest,
    ) -> QuestionResponse:
        """Generate grounded questions using RetrievalService + QuestionGenerator, validate, and save to repository."""
        logger.info(
            f"Question generation requested: topic='{request.topic}', "
            f"type='{request.question_type.value}', difficulty='{request.difficulty.value}', count={request.count}"
        )

        query_str = request.topic if request.topic and request.topic.strip() else "key concepts study material"

        # 1. Retrieve grounded study material using Phase 2 hybrid retrieval
        context = self.retrieval_service.retrieve(query=query_str, top_k=5)
        if not context:
            logger.warning(f"No study material context retrieved for topic '{request.topic}'.")
            return QuestionResponse(questions=[])

        # 2. Generate questions from context
        raw_questions = self.generator.generate(context, request)

        # 3. Validate and deduplicate questions
        valid_questions: list[Question] = []
        for q in raw_questions:
            try:
                # Validate structure & answer rules
                validated_q = self.validator.validate(q)

                # Check duplicate
                if self.repository.exists_similar(validated_q.question_text):
                    logger.info(f"Discarding duplicate question: '{validated_q.question_text}'")
                    continue

                # Save to persistent repository
                self.repository.save(validated_q)
                valid_questions.append(validated_q)

            except Exception as e:
                logger.warning(f"Discarding invalid generated question: {e}")

        logger.info(f"Successfully generated and saved {len(valid_questions)} questions.")
        return QuestionResponse(questions=valid_questions)

    def get_existing(
        self,
        request: QuestionRequest,
    ) -> QuestionResponse:
        """Search existing questions from the repository database matching request parameters with graceful difficulty fallback."""
        existing = self.repository.search(
            topic=request.topic,
            question_type=request.question_type,
            difficulty=request.difficulty,
            limit=request.count,
        )
        if not existing and request.topic:
            # Fallback to searching topic without strict difficulty constraint
            existing = self.repository.search(
                topic=request.topic,
                question_type=request.question_type,
                limit=request.count,
            )
        return QuestionResponse(questions=existing)
