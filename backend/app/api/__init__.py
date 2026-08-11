from app.api.documents import router as documents_router
from app.api.chat import router as chat_router
from app.api.questions import router as questions_router
from app.api.attempts import router as attempts_router
from app.api.learners import router as learners_router
from app.api.adaptive import router as adaptive_router
from app.api.sessions import router as sessions_router
from app.api.tutor import router as tutor_router
from app.api.exams import router as exams_router
from app.api.preparations import router as preparations_router

__all__ = [
    "documents_router",
    "chat_router",
    "questions_router",
    "attempts_router",
    "learners_router",
    "adaptive_router",
    "sessions_router",
    "tutor_router",
    "exams_router",
    "preparations_router",
]
