from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings and configuration layer for Phase 1-4."""

    ollama_base_url: str = "http://localhost:11434"
    llm_model: str = "qwen2.5:7b-instruct-q5_K_M"
    embedding_model: str = "nomic-embed-text:latest"

    chunk_size: int = 800
    chunk_overlap: int = 100

    # Retrieval configuration
    retrieval_top_k: int = 5
    dense_top_k: int = 10
    sparse_top_k: int = 10
    rerank_top_k: int = 5
    rrf_k: int = 60

    # Answer Evaluation configuration
    numerical_tolerance: float = 0.01

    vector_store_path: str = "./data/vector_store"
    upload_dir: str = "./data/uploads"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return a cached instance of system settings."""
    return Settings()
