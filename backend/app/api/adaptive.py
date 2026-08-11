import logging
from fastapi import APIRouter, HTTPException, Query, status, Depends
from app.adaptive.service import AdaptiveService
from app.deps import get_adaptive_service
from app.models.adaptive import PracticeResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/adaptive", tags=["adaptive"])


@router.get("/practice/{user_id}", response_model=PracticeResponse, status_code=status.HTTP_200_OK)
async def get_adaptive_practice(
    user_id: str,
    count: int = Query(5, ge=1, le=20, description="Requested number of practice questions"),
    adaptive_service: AdaptiveService = Depends(get_adaptive_service),
) -> PracticeResponse:
    """Generate adaptive practice plan and questions for a student based on their learner state."""
    try:
        response = adaptive_service.get_next_practice(user_id=user_id, count=count)
        return response
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(ve),
        )
    except Exception as e:
        logger.error(f"Error generating adaptive practice session for user '{user_id}': {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate adaptive practice session: {str(e)}",
        )
