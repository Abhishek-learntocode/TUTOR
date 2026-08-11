from app.api.documents import router as documents_router
from app.api.chat import router as chat_router
from app.api.questions import router as questions_router
from app.api.attempts import router as attempts_router

__all__ = ["documents_router", "chat_router", "questions_router", "attempts_router"]
