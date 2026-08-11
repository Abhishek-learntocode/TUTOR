import logging
import uuid
from datetime import datetime, timezone
from app.exams.service import ExamService
from app.models.preparation import Preparation
from app.preparations.repository import PreparationRepository

logger = logging.getLogger(__name__)


class PreparationService:
    """Service managing the lifecycle and context of student preparations."""

    def __init__(self, repository: PreparationRepository, exam_service: ExamService):
        self.repository = repository
        self.exam_service = exam_service

    def create(
        self,
        user_id: str,
        name: str,
        preparation_type: str = "exam",
        exam_key: str | None = None,
    ) -> Preparation:
        """Create a new preparation context for student."""
        norm_type = preparation_type.strip().lower()
        if norm_type not in ["exam", "custom"]:
            raise ValueError("preparation_type must be either 'exam' or 'custom'")

        if norm_type == "exam":
            if not exam_key:
                raise ValueError("exam_key is required when preparation_type is 'exam'")
            if not self.exam_service.validate_exam(exam_key):
                raise ValueError(f"Exam profile '{exam_key}' is invalid or not found.")
        else:
            exam_key = None

        prep_id = f"prep_{uuid.uuid4().hex[:8]}"
        prep = Preparation(
            preparation_id=prep_id,
            user_id=user_id,
            name=name.strip(),
            type=norm_type,
            exam_key=exam_key,
            created_at=datetime.now(timezone.utc),
        )

        self.repository.save(prep)
        logger.info(f"Created Preparation '{prep_id}' ({name}) for user '{user_id}'")
        return prep

    def get(self, preparation_id: str) -> Preparation:
        """Retrieve single Preparation by preparation_id."""
        prep = self.repository.get(preparation_id)
        if not prep:
            raise ValueError(f"Preparation with ID '{preparation_id}' was not found.")
        return prep

    def list_for_user(self, user_id: str) -> list[Preparation]:
        """List all preparations belonging to a user_id."""
        return self.repository.list_for_user(user_id)

    def delete(self, preparation_id: str) -> None:
        """Delete preparation context by preparation_id."""
        self.get(preparation_id)  # Raises ValueError if not found
        self.repository.delete(preparation_id)
