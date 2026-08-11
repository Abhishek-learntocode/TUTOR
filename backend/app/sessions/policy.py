import logging
from app.models.attempt import EvaluationResult
from app.models.session import SessionAction, SessionState, SessionStatus

logger = logging.getLogger(__name__)


class SessionPolicy:
    """Pure, deterministic policy for deciding the next tutor session action based on session state and evaluation feedback."""

    def decide(
        self,
        session: SessionState,
        evaluation: EvaluationResult | None,
    ) -> SessionAction:
        """Determine the next SessionAction to take."""
        if session.status != SessionStatus.ACTIVE:
            logger.info(f"Session '{session.session_id}' status is '{session.status.value}'; deciding COMPLETE.")
            return SessionAction.COMPLETE

        if session.actions_taken >= session.max_actions:
            logger.info(
                f"Session '{session.session_id}' reached max actions ({session.actions_taken}/{session.max_actions}); deciding COMPLETE."
            )
            return SessionAction.COMPLETE

        # If no evaluation yet (initial state), ask next question
        if evaluation is None:
            return SessionAction.ASK_QUESTION

        # If answer was correct, continue with next question
        if evaluation.is_correct:
            return SessionAction.ASK_QUESTION

        # If answer was incorrect, provide grounded concept explanation
        return SessionAction.EXPLAIN
