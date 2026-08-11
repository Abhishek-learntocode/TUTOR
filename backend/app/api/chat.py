import logging
from fastapi import APIRouter, HTTPException, status, Depends
from app.deps import get_rag_service
from app.models.rag import RAGRequest, RAGResponse
from app.rag.service import RAGService

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=RAGResponse, status_code=status.HTTP_200_OK)
async def chat(
    request: RAGRequest,
    rag_service: RAGService = Depends(get_rag_service),
) -> RAGResponse:
    """Process user question and return grounded RAG response with citations."""
    if not request.question.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be empty or whitespace.",
        )

    try:
        response = rag_service.query(request)
        return response
    except Exception as e:
        logger.error(f"Error processing chat query '{request.question}': {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate RAG response: {str(e)}",
        )
