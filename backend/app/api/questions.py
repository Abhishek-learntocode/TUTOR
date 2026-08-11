import logging
from fastapi import APIRouter, HTTPException, status, Depends
from app.deps import get_question_service
from app.models.question import QuestionRequest, QuestionResponse
from app.questions.service import QuestionService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/questions", tags=["questions"])


@router.post("", response_model=QuestionResponse, status_code=status.HTTP_200_OK)
async def generate_questions(
    request: QuestionRequest,
    question_service: QuestionService = Depends(get_question_service),
) -> QuestionResponse:
    """Generate or retrieve practice exam questions grounded in indexed study material."""
    try:
        response = question_service.generate(request)
        return response
    except Exception as e:
        logger.error(f"Error generating questions for request {request}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate practice questions: {str(e)}",
        )
