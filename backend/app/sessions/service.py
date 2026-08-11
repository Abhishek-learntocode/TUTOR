import logging
import uuid
from datetime import datetime, timezone
from app.adaptive.service import AdaptiveService
from app.attempts.service import AttemptService
from app.models.attempt import AttemptRequest
from app.models.rag import RAGRequest
from app.models.session import (
    SessionAction,
    SessionResponse,
    SessionState,
    SessionStatus,
)
from app.questions.service import QuestionService
from app.rag.service import RAGService
from app.sessions.policy import SessionPolicy

logger = logging.getLogger(__name__)


class SessionService:
    """Application-level coordinator for continuous tutor study sessions, combining adaptive planning, answer evaluation, learner updates, and grounded concept explanations."""

    def __init__(
        self,
        adaptive_service: AdaptiveService,
        attempt_service: AttemptService,
        rag_service: RAGService,
        policy: SessionPolicy,
        question_service: QuestionService,
    ):
        self.adaptive_service = adaptive_service
        self.attempt_service = attempt_service
        self.rag_service = rag_service
        self.policy = policy
        self.question_service = question_service
        self._sessions: dict[str, SessionState] = {}

    def start(self, user_id: str, max_actions: int = 20) -> SessionResponse:
        """Start a new continuous tutor study session, serving the initial adaptive question."""
        logger.info(f"Starting new tutor session for user '{user_id}' with max_actions={max_actions}")

        # 1. Fetch initial adaptive practice recommendation from AdaptiveService
        adaptive_resp = self.adaptive_service.get_next_practice(user_id=user_id, count=1)
        if not adaptive_resp.questions:
            raise ValueError("No practice questions available for adaptive session.")

        first_q = adaptive_resp.questions[0]
        now = datetime.now(timezone.utc)
        session_id = f"sess_{uuid.uuid4().hex[:8]}"

        session = SessionState(
            session_id=session_id,
            user_id=user_id,
            status=SessionStatus.ACTIVE,
            current_question_id=first_q.id,
            current_topic=first_q.topic,
            question_count=1,
            correct_count=0,
            current_streak=0,
            last_evaluation=None,
            actions_taken=1,
            max_actions=max_actions,
            started_at=now,
            updated_at=now,
        )

        self._sessions[session_id] = session
        logger.info(f"Initialized active session '{session_id}' with initial question '{first_q.id}'")

        return SessionResponse(
            session=session,
            action=SessionAction.ASK_QUESTION,
            question=first_q,
        )

    def submit_answer(self, session_id: str, answer: str) -> SessionResponse:
        """Process student answer in an active session, update state & metrics, and determine next session action."""
        session = self._sessions.get(session_id)
        if not session:
            raise ValueError(f"Session with ID '{session_id}' was not found.")
        if session.status != SessionStatus.ACTIVE:
            raise ValueError(f"Session '{session_id}' is not active (current status: '{session.status.value}').")
        if not session.current_question_id:
            raise ValueError(f"Session '{session_id}' has no active question waiting for an answer.")

        # 1. Evaluate answer and auto-update learner state via AttemptService
        attempt_req = AttemptRequest(
            user_id=session.user_id,
            question_id=session.current_question_id,
            answer=answer,
        )
        attempt_resp = self.attempt_service.submit(attempt_req)
        evaluation = attempt_resp.attempt.evaluation

        # 2. Update session state metrics
        session.actions_taken += 1
        session.last_evaluation = evaluation
        session.updated_at = datetime.now(timezone.utc)

        if evaluation.is_correct:
            session.correct_count += 1
            session.current_streak += 1
        else:
            session.current_streak = 0

        # 3. Decide next session action using SessionPolicy
        next_action = self.policy.decide(session, evaluation)
        logger.info(
            f"Session '{session_id}': action {session.actions_taken}/{session.max_actions}, "
            f"eval_correct={evaluation.is_correct}, next_action='{next_action.value}'"
        )

        # 4. Execute next action logic
        if next_action == SessionAction.EXPLAIN:
            # Generate grounded concept explanation using Phase 1/2 RAGService
            topic_str = session.current_topic or "study material concept"
            rag_query = f"Explain the concept of {topic_str} in detail based on the study material."
            try:
                rag_resp = self.rag_service.chat(RAGRequest(question=rag_query))
                explanation_text = rag_resp.answer
            except Exception as e:
                logger.error(f"Failed to generate grounded RAG explanation: {e}")
                explanation_text = (
                    f"Incorrect answer. {evaluation.feedback} Correct solution explanation: {evaluation.explanation}"
                )

            return SessionResponse(
                session=session,
                action=SessionAction.EXPLAIN,
                evaluation=evaluation,
                explanation=explanation_text,
            )

        elif next_action == SessionAction.ASK_QUESTION:
            # Fetch next adaptive question via AdaptiveService
            adaptive_resp = self.adaptive_service.get_next_practice(user_id=session.user_id, count=1)
            next_q = adaptive_resp.questions[0]

            session.current_question_id = next_q.id
            session.current_topic = next_q.topic
            session.question_count += 1

            return SessionResponse(
                session=session,
                action=SessionAction.ASK_QUESTION,
                evaluation=evaluation,
                question=next_q,
            )

        else:  # SessionAction.COMPLETE
            session.status = SessionStatus.COMPLETED
            return SessionResponse(
                session=session,
                action=SessionAction.COMPLETE,
                evaluation=evaluation,
            )

    def get_session(self, session_id: str) -> SessionState:
        """Fetch current state of a session by session_id."""
        session = self._sessions.get(session_id)
        if not session:
            raise ValueError(f"Session with ID '{session_id}' was not found.")
        return session

    def complete(self, session_id: str) -> SessionState:
        """Explicitly transition a session status to COMPLETED."""
        session = self.get_session(session_id)
        session.status = SessionStatus.COMPLETED
        session.updated_at = datetime.now(timezone.utc)
        logger.info(f"Explicitly completed session '{session_id}'")
        return session
