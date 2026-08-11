from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings and configuration layer for Phase 1-9."""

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

    # Learner Model configuration
    recent_attempt_window: int = 10
    mastery_recent_weight: float = 0.6
    mastery_overall_weight: float = 0.4

    # Adaptive Practice configuration
    adaptive_default_count: int = 5
    adaptive_max_count: int = 20
    mastery_easy_threshold: float = 0.40
    mastery_medium_threshold: float = 0.70
    recent_accuracy_difficulty_threshold: float = 0.50
    priority_mastery_weight: float = 0.50
    priority_recent_weight: float = 0.30
    priority_error_weight: float = 0.20

    # Session configuration
    session_default_max_actions: int = 20
    session_max_actions: int = 50

    # Exam-Aware configuration
    exam_profile_dir: str = "./data/exams"
    exam_weakness_weight: float = 0.60
    exam_importance_weight: float = 0.40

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
