import logging
from app.adaptive.planner import PracticePlanner
from app.adaptive.topic_selector import TopicSelector
from app.learners.service import LearnerService
from app.models.adaptive import PracticePlan, PracticeResponse
from app.models.question import Question, QuestionRequest, QuestionType
from app.questions.service import QuestionService

logger = logging.getLogger(__name__)


class AdaptiveService:
    """Coordinator for deterministic next-action practice selection, planning, and practice question retrieval."""

    def __init__(
        self,
        learner_service: LearnerService,
        topic_selector: TopicSelector,
        planner: PracticePlanner,
        question_service: QuestionService,
    ):
        self.learner_service = learner_service
        self.topic_selector = topic_selector
        self.planner = planner
        self.question_service = question_service

    def get_next_practice(
        self,
        user_id: str,
        count: int = 5,
    ) -> PracticeResponse:
        """Select weak topic, create practice plan, retrieve or generate questions, and return response."""
        logger.info(f"Generating adaptive practice session for user '{user_id}' with requested count {count}")

        # 1. Fetch learner history for user
        learner_states = self.learner_service.get_state(user_id=user_id)
        if not learner_states:
            logger.info(f"No learner state records found for user '{user_id}'")
            raise ValueError("No learner history available yet. Complete some practice questions first.")

        # 2. Select target topic based on priority score policy
        selected_state = self.topic_selector.select(learner_states)
        if not selected_state:
            raise ValueError("No learner history available yet. Complete some practice questions first.")

        # 3. Create practice plan (difficulty, count, focus_error_type)
        plan = self.planner.create_plan(selected_state, count=count)

        # 4. Fetch questions from QuestionService
        questions = self._get_practice_questions(plan)

        return PracticeResponse(plan=plan, questions=questions)

    def _get_practice_questions(self, plan: PracticePlan) -> list[Question]:
        """Fetch existing questions matching topic and difficulty, generating additional ones if necessary."""
        q_request = QuestionRequest(
            topic=plan.topic_key,
            question_type=QuestionType.MCQ,
            difficulty=plan.difficulty,
            count=plan.count,
        )

        # Step 4a: Check existing question repository first
        existing_resp = self.question_service.get_existing(q_request)
        questions = list(existing_resp.questions)

        # Step 4b: Generate additional questions if existing questions count < plan.count
        if len(questions) < plan.count:
            needed = plan.count - len(questions)
            logger.info(
                f"Topic '{plan.topic_key}' has {len(questions)} existing questions; "
                f"generating {needed} additional questions via QuestionService."
            )
            try:
                gen_request = QuestionRequest(
                    topic=plan.topic_key,
                    question_type=QuestionType.MCQ,
                    difficulty=plan.difficulty,
                    count=needed,
                )
                gen_resp = self.question_service.generate(gen_request)
                questions.extend(gen_resp.questions)
            except Exception as e:
                logger.warning(
                    f"Failed to generate additional questions for topic '{plan.topic_key}': {e}. "
                    f"Returning {len(questions)} available questions."
                )

        return questions[: plan.count]
