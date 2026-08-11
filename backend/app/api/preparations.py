import logging
from fastapi import APIRouter, Depends, HTTPException, status
from app.deps import get_preparation_service
from app.models.preparation import (
    PreparationCreateRequest,
    PreparationListResponse,
    PreparationResponse,
)
from app.preparations.service import PreparationService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/preparations", tags=["preparations"])


@router.get("/{user_id}", response_model=PreparationListResponse, status_code=status.HTTP_200_OK)
async def list_user_preparations(
    user_id: str,
    service: PreparationService = Depends(get_preparation_service),
) -> PreparationListResponse:
    """List all preparation contexts for a student user_id."""
    preps = service.list_for_user(user_id)
    return PreparationListResponse(preparations=preps)


@router.post("", response_model=PreparationResponse, status_code=status.HTTP_201_CREATED)
async def create_preparation(
    request: PreparationCreateRequest,
    service: PreparationService = Depends(get_preparation_service),
) -> PreparationResponse:
    """Create a new preparation context for a student."""
    try:
        prep = service.create(
            user_id=request.user_id,
            name=request.name,
            preparation_type=request.type,
            exam_key=request.exam_key,
        )
        return PreparationResponse(preparation=prep)
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))
    except Exception as e:
        logger.error(f"Error creating preparation: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to create preparation: {str(e)}",
        )


@router.get("/detail/{preparation_id}", response_model=PreparationResponse, status_code=status.HTTP_200_OK)
async def get_preparation_detail(
    preparation_id: str,
    service: PreparationService = Depends(get_preparation_service),
) -> PreparationResponse:
    """Retrieve details of a single preparation context by preparation_id."""
    try:
        prep = service.get(preparation_id)
        return PreparationResponse(preparation=prep)
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(ve))


@router.delete("/{preparation_id}", status_code=status.HTTP_200_OK)
async def delete_preparation(
    preparation_id: str,
    service: PreparationService = Depends(get_preparation_service),
):
    """Delete a preparation context by preparation_id."""
    try:
        service.delete(preparation_id)
        return {"status": "deleted", "preparation_id": preparation_id}
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(ve))
