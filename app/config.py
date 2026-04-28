# Config via pydantic-settings. Loads from .env, validates types.

from pydantic_settings import BaseSettings, SettingsConfigDict
from functools import lru_cache
from typing import Optional, List


class Settings(BaseSettings):
    # LLM provider: "ollama" (local, free) or "anthropic" (API)
    LLM_PROVIDER: str = "ollama"

    # Ollama
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3.2"

    # Anthropic (optional)
    ANTHROPIC_API_KEY: Optional[str] = None

    # Embeddings - MiniLM is fast enough and quality is fine for our use case
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    CHROMA_PERSIST_DIR: str = "data/vector_store"

    # Chunking - 512 tokens with 50 overlap works ok
    # TODO: experiment with smaller chunks for more precise retrieval
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 50

    TOP_K_RETRIEVAL: int = 5
    CACHE_TTL: int = 3600  # 1 hour

    # Models for classification and generation
    INTENT_CLASSIFIER_MODEL: str = "llama3.2"
    GENERATION_MODEL: str = "llama3.2"

    DOMAIN_NAME: str = "the provided knowledge base"

    # CORS - defaults to localhost only
    CORS_ORIGINS: List[str] = ["http://localhost:3000", "http://localhost:8000"]

    # Rate limiting
    # TODO: move to Redis before prod
    RATE_LIMIT_RPM: int = 60
    RATE_LIMIT_BURST: int = 15

    # Reranker - improves precision but adds ~100ms latency
    RERANKER_MODEL: str = "BAAI/bge-reranker-base"
    RERANK_TOP_K: int = 5

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore"  # Ignore extra env vars not defined here
    )


@lru_cache()
def get_settings() -> Settings:
    """Cached singleton."""
    return Settings()
