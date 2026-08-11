import logging
from fastapi import FastAPI
from app.api.documents import router as documents_router
from app.api.chat import router as chat_router
from app.config import get_settings

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ai_tutor")

settings = get_settings()

app = FastAPI(
    title="AI Tutor Phase 1 — Basic Local RAG API",
    description="Local RAG pipeline for competitive-exam preparation",
    version="0.1.0",
)

app.include_router(documents_router)
app.include_router(chat_router)


@app.get("/")
def read_root():
    return {
        "status": "online",
        "llm_model": settings.llm_model,
        "embedding_model": settings.embedding_model,
        "ollama_base_url": settings.ollama_base_url,
    }
