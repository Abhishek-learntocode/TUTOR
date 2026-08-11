import logging
from fastapi import FastAPI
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
from app.config import get_settings

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ai_tutor")

settings = get_settings()

app = FastAPI(
    title="AI Tutor — Preparation-Centric API",
    description="Preparation Context, Local RAG, Adaptive Practice, Tutor Session, LangGraph Agent & Exam-Aware Preparation system",
    version="1.0.0",
)

app.include_router(documents_router)
app.include_router(chat_router)
app.include_router(questions_router)
app.include_router(attempts_router)
app.include_router(learners_router)
app.include_router(adaptive_router)
app.include_router(sessions_router)
app.include_router(tutor_router)
app.include_router(exams_router)
app.include_router(preparations_router)


@app.get("/")
def read_root():
    return {
        "status": "online",
        "llm_model": settings.llm_model,
        "embedding_model": settings.embedding_model,
        "ollama_base_url": settings.ollama_base_url,
    }
