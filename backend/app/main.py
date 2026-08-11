import logging
from fastapi import FastAPI
from app.api.documents import router as documents_router
from app.api.chat import router as chat_router
from app.api.questions import router as questions_router
from app.config import get_settings

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ai_tutor")

settings = get_settings()

app = FastAPI(
    title="AI Tutor — RAG & Question Generation API",
    description="Local RAG pipeline & practice question generation system",
    version="0.3.0",
)

app.include_router(documents_router)
app.include_router(chat_router)
app.include_router(questions_router)


@app.get("/")
def read_root():
    return {
        "status": "online",
        "llm_model": settings.llm_model,
        "embedding_model": settings.embedding_model,
        "ollama_base_url": settings.ollama_base_url,
    }
