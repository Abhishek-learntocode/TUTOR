import logging
from fastapi import APIRouter, HTTPException, status, Depends
from app.deps import get_session_service
from app.models.session import (
    SessionAnswerRequest,
    SessionResponse,
    SessionStartRequest,
    SessionState,
)
from app.sessions.service import SessionService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/sessions", tags=["sessions"])


@router.post("", response_model=SessionResponse, status_code=status.HTTP_201_CREATED)
async def start_session(
    request: SessionStartRequest,
    session_service: SessionService = Depends(get_session_service),
) -> SessionResponse:
    """Initialize a new adaptive tutor study session."""
    try:
        response = session_service.start(user_id=request.user_id, max_actions=request.max_actions)
        return response
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(ve),
        )
    except Exception as e:
        logger.error(f"Error starting tutor session for user '{request.user_id}': {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to start tutor session: {str(e)}",
        )


@router.post("/{session_id}/answer", response_model=SessionResponse, status_code=status.HTTP_200_OK)
async def submit_session_answer(
    session_id: str,
    request: SessionAnswerRequest,
    session_service: SessionService = Depends(get_session_service),
) -> SessionResponse:
    """Submit a student answer in an active session, evaluating performance and triggering next action."""
    try:
        response = session_service.submit_answer(session_id=session_id, answer=request.answer)
        return response
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(ve),
        )
    except Exception as e:
        logger.error(f"Error submitting answer in session '{session_id}': {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process session answer: {str(e)}",
        )


@router.get("/{session_id}", response_model=SessionState, status_code=status.HTTP_200_OK)
async def get_session_state(
    session_id: str,
    session_service: SessionService = Depends(get_session_service),
) -> SessionState:
    """Retrieve current state of a tutor session."""
    try:
        return session_service.get_session(session_id)
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(ve),
        )


@router.post("/{session_id}/complete", response_model=SessionState, status_code=status.HTTP_200_OK)
async def complete_session(
    session_id: str,
    session_service: SessionService = Depends(get_session_service),
) -> SessionState:
    """Explicitly transition a session to COMPLETED status."""
    try:
        return session_service.complete(session_id)
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(ve),
        )
