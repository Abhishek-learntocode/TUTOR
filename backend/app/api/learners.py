import logging
from fastapi import APIRouter, HTTPException, status, Depends
from app.deps import get_learner_service
from app.learners.service import LearnerService
from app.models.learner import LearnerStateResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/learners", tags=["learners"])


@router.get("/{user_id}", response_model=LearnerStateResponse, status_code=status.HTTP_200_OK)
async def get_user_learner_states(
    user_id: str,
    learner_service: LearnerService = Depends(get_learner_service),
) -> LearnerStateResponse:
    """Retrieve all topic performance states for a given student user_id."""
    states = learner_service.get_state(user_id=user_id)
    return LearnerStateResponse(states=states)


@router.get("/{user_id}/{topic_key}", response_model=LearnerStateResponse, status_code=status.HTTP_200_OK)
async def get_user_topic_state(
    user_id: str,
    topic_key: str,
    learner_service: LearnerService = Depends(get_learner_service),
) -> LearnerStateResponse:
    """Retrieve performance state for a specific topic and user_id."""
    states = learner_service.get_state(user_id=user_id, topic_key=topic_key)
    if not states:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No learner state found for user '{user_id}' and topic '{topic_key}'.",
        )
    return LearnerStateResponse(states=states)
