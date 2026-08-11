import logging
from fastapi import APIRouter, HTTPException, status, Depends
from app.attempts.service import AttemptService
from app.deps import get_attempt_service
from app.models.attempt import Attempt, AttemptRequest, AttemptResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/attempts", tags=["attempts"])


@router.post("", response_model=AttemptResponse, status_code=status.HTTP_201_CREATED)
async def submit_attempt(
    request: AttemptRequest,
    attempt_service: AttemptService = Depends(get_attempt_service),
) -> AttemptResponse:
    """Submit student answer for evaluation and record attempt."""
    try:
        response = attempt_service.submit(request)
        return response
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(ve),
        )
    except Exception as e:
        logger.error(f"Error evaluating attempt for request {request}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process attempt submission: {str(e)}",
        )


@router.get("/{attempt_id}", response_model=Attempt, status_code=status.HTTP_200_OK)
async def get_attempt(
    attempt_id: str,
    attempt_service: AttemptService = Depends(get_attempt_service),
) -> Attempt:
    """Retrieve details of a single attempt by attempt_id."""
    attempt = attempt_service.get_attempt(attempt_id)
    if not attempt:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Attempt with ID '{attempt_id}' not found.",
        )
    return attempt


@router.get("/user/{user_id}", response_model=list[Attempt], status_code=status.HTTP_200_OK)
async def get_user_attempts(
    user_id: str,
    attempt_service: AttemptService = Depends(get_attempt_service),
) -> list[Attempt]:
    """Retrieve attempt submission history for a given user_id."""
    attempts = attempt_service.get_user_attempts(user_id)
    return attempts
