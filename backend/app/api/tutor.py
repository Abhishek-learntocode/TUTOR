import logging
from fastapi import APIRouter, HTTPException, status, Depends
from app.deps import get_tutor_graph
from app.models.tutor import TutorChatRequest, TutorChatResponse
from app.tutor.graph import TutorGraph

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/tutor", tags=["tutor"])


@router.post("/chat", response_model=TutorChatResponse, status_code=status.HTTP_200_OK)
async def tutor_chat(
    request: TutorChatRequest,
    tutor_graph: TutorGraph = Depends(get_tutor_graph),
) -> TutorChatResponse:
    """Process student message through LangGraph agentic tutor workflow."""
    try:
        response = tutor_graph.invoke(
            user_id=request.user_id,
            message=request.message,
            session_id=request.session_id,
            preparation_id=request.preparation_id,
        )
        return response
    except Exception as e:
        logger.error(f"Error in tutor chat for user '{request.user_id}': {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process tutor chat: {str(e)}",
        )
