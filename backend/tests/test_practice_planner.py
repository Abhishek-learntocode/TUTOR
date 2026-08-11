from datetime import datetime, timezone
import pytest
from app.adaptive.planner import PracticePlanner
from app.models.attempt import ErrorType
from app.models.learner import LearnerState
from app.models.question import Difficulty


def create_state(mastery: float, recent_acc: float, errors: dict[ErrorType, int] = None) -> LearnerState:
    return LearnerState(
        user_id="u1",
        topic_key="optics",
        attempt_count=10,
        correct_count=int(mastery * 10),
        accuracy=mastery,
        recent_accuracy=recent_acc,
        mastery_score=mastery,
        error_counts=errors or {},
        updated_at=datetime.now(timezone.utc),
    )


def test_planner_difficulty_thresholds():
    planner = PracticePlanner()

    # Low mastery (< 0.40) -> EASY
    plan_easy = planner.create_plan(create_state(0.25, 0.60))
    assert plan_easy.difficulty == Difficulty.EASY

    # Medium mastery (0.40 <= m < 0.70) -> MEDIUM
    plan_med = planner.create_plan(create_state(0.55, 0.60))
    assert plan_med.difficulty == Difficulty.MEDIUM

    # High mastery (>= 0.70) -> HARD
    plan_hard = planner.create_plan(create_state(0.85, 0.80))
    assert plan_hard.difficulty == Difficulty.HARD


def test_planner_recent_accuracy_downgrade():
    planner = PracticePlanner()

    # High overall mastery (0.85), but low recent accuracy (0.40 < 0.50) -> downgraded from HARD to MEDIUM
    plan = planner.create_plan(create_state(0.85, 0.40))
    assert plan.difficulty == Difficulty.MEDIUM

    # Medium overall mastery (0.55), but low recent accuracy (0.30 < 0.50) -> downgraded from MEDIUM to EASY
    plan_med = planner.create_plan(create_state(0.55, 0.30))
    assert plan_med.difficulty == Difficulty.EASY


def test_planner_focus_error_type():
    planner = PracticePlanner()

    # Dominant conceptual error (count=5 >= 2)
    state_errors = create_state(
        0.40, 0.50, {ErrorType.CONCEPTUAL: 5, ErrorType.CALCULATION: 1}
    )
    plan = planner.create_plan(state_errors)
    assert plan.focus_error_type == ErrorType.CONCEPTUAL

    # Single error (count=1 < 2) -> focus_error_type should be None
    state_single = create_state(0.40, 0.50, {ErrorType.CARELESS: 1})
    plan_single = planner.create_plan(state_single)
    assert plan_single.focus_error_type is None


def test_planner_count_clamping():
    planner = PracticePlanner(max_count=20)
    state = create_state(0.5, 0.5)

    assert planner.create_plan(state, count=5).count == 5
    assert planner.create_plan(state, count=0).count == 1
    assert planner.create_plan(state, count=50).count == 20
