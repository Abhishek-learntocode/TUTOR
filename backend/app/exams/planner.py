import logging
from app.exams.service import ExamService
from app.learners.service import LearnerService
from app.models.exam import ExamPracticePlan, ExamReadiness
from app.models.learner import normalize_topic
from app.models.question import Difficulty

logger = logging.getLogger(__name__)


class ExamPlanner:
    """Combines competitive exam topic weights with student learner states to derive exam-aware practice plans and readiness metrics."""

    def __init__(
        self,
        exam_service: ExamService,
        learner_service: LearnerService,
        weakness_weight: float = 0.60,
        importance_weight: float = 0.40,
    ):
        weights_sum = weakness_weight + importance_weight
        if abs(weights_sum - 1.0) > 1e-4:
            raise ValueError("weakness_weight and importance_weight must sum to 1.0")

        self.exam_service = exam_service
        self.learner_service = learner_service
        self.weakness_weight = weakness_weight
        self.importance_weight = importance_weight

    def create_plan(
        self,
        user_id: str,
        exam_key: str,
        count: int = 5,
    ) -> ExamPracticePlan:
        """Create a deterministic ExamPracticePlan prioritizing high exam weight and high learner weakness."""
        profile = self.exam_service.get_exam(exam_key)
        learner_states = self.learner_service.get_state(user_id=user_id)
        state_map = {s.topic_key: s for s in learner_states}

        best_topic: str | None = None
        best_priority = -1.0
        best_mastery = 0.50
        best_recent_acc = 0.50
        best_weight = 0.0

        for topic, weight in profile.topic_weights.items():
            norm_topic = normalize_topic(topic)
            state = state_map.get(norm_topic)

            if state:
                mastery = state.mastery_score
                recent_acc = state.recent_accuracy
            else:
                mastery = 0.50  # Neutral default for unattempted syllabus topic
                recent_acc = 0.50

            weakness = 1.0 - mastery
            priority = (self.weakness_weight * weakness) + (self.importance_weight * weight)

            if priority > best_priority:
                best_priority = priority
                best_topic = norm_topic
                best_mastery = mastery
                best_recent_acc = recent_acc
                best_weight = weight

        if not best_topic:
            best_topic = list(profile.topic_weights.keys())[0] if profile.topic_weights else "general"

        # Determine difficulty
        if best_mastery < 0.40:
            difficulty = Difficulty.EASY
        elif best_mastery < 0.70:
            difficulty = Difficulty.MEDIUM
        else:
            difficulty = Difficulty.HARD

        if best_recent_acc < 0.50:
            if difficulty == Difficulty.HARD:
                difficulty = Difficulty.MEDIUM
            elif difficulty == Difficulty.MEDIUM:
                difficulty = Difficulty.EASY

        reason = (
            f"Prioritized '{best_topic}' for {profile.name} (exam weight={best_weight:.2f}, "
            f"learner weakness={1.0 - best_mastery:.2f}, priority={best_priority:.4f})."
        )

        logger.info(f"ExamPlanner: user='{user_id}', exam='{exam_key}', selected_topic='{best_topic}'")

        return ExamPracticePlan(
            exam_key=profile.exam_key,
            topic_key=best_topic,
            difficulty=difficulty,
            question_count=max(1, min(20, count)),
            priority_score=round(best_priority, 4),
            reason=reason,
        )

    def calculate_readiness(self, user_id: str, exam_key: str) -> ExamReadiness:
        """Calculate deterministic exam readiness score and weighted topic coverage."""
        profile = self.exam_service.get_exam(exam_key)
        learner_states = self.learner_service.get_state(user_id=user_id)
        state_map = {s.topic_key: s for s in learner_states}

        covered_weight = 0.0
        total_weight = sum(profile.topic_weights.values()) or 1.0
        mastery_list: list[float] = []
        topic_priorities: list[tuple[str, float]] = []

        for topic, weight in profile.topic_weights.items():
            norm_topic = normalize_topic(topic)
            state = state_map.get(norm_topic)

            if state and state.attempt_count > 0:
                covered_weight += weight
                mastery_list.append(state.mastery_score)
                weakness = 1.0 - state.mastery_score
            else:
                weakness = 0.50

            priority = (self.weakness_weight * weakness) + (self.importance_weight * weight)
            topic_priorities.append((norm_topic, priority))

        coverage = round(covered_weight / total_weight, 4)
        avg_mastery = round(sum(mastery_list) / len(mastery_list), 4) if mastery_list else 0.0
        readiness_score = round((0.70 * avg_mastery) + (0.30 * coverage), 4)

        topic_priorities.sort(key=lambda x: x[1], reverse=True)
        top_priority_topics = [t[0] for t in topic_priorities[:3]]

        return ExamReadiness(
            exam_key=profile.exam_key,
            readiness_score=readiness_score,
            coverage=coverage,
            average_mastery=avg_mastery,
            priority_topics=top_priority_topics,
        )
