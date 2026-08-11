import json
import logging
import os
from app.models.exam import ExamProfile
from app.models.learner import normalize_topic

logger = logging.getLogger(__name__)


class ExamService:
    """Service providing access to competitive exam syllabus profiles and topic weightage configuration."""

    def __init__(self, profile_dir: str = "./data/exams"):
        self.profile_dir = profile_dir
        self._cache: dict[str, ExamProfile] = {}
        self._load_profiles()

    def _load_profiles(self) -> None:
        """Load exam profile JSON files from profile_dir."""
        if not os.path.exists(self.profile_dir):
            os.makedirs(self.profile_dir, exist_ok=True)
            return

        for filename in os.listdir(self.profile_dir):
            if filename.endswith(".json"):
                filepath = os.path.join(self.profile_dir, filename)
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        data = json.load(f)

                    # Normalize topic keys in topic_weights
                    if "topic_weights" in data:
                        norm_weights = {normalize_topic(k): float(v) for k, v in data["topic_weights"].items()}
                        data["topic_weights"] = norm_weights

                    profile = ExamProfile.model_validate(data)
                    self._cache[profile.exam_key] = profile
                    logger.info(f"Loaded exam profile '{profile.exam_key}' ({profile.name})")
                except Exception as e:
                    logger.error(f"Failed to load exam profile file '{filename}': {e}")

    def get_exam(self, exam_key: str) -> ExamProfile:
        """Fetch ExamProfile by exam_key string identifier."""
        norm_key = exam_key.strip().lower()
        profile = self._cache.get(norm_key)
        if not profile:
            raise ValueError(f"Exam profile with key '{exam_key}' was not found.")
        return profile

    def list_exams(self) -> list[ExamProfile]:
        """List all loaded ExamProfile objects."""
        return list(self._cache.values())

    def validate_exam(self, exam_key: str) -> bool:
        """Check whether an exam_key exists in configuration."""
        norm_key = exam_key.strip().lower()
        return norm_key in self._cache
