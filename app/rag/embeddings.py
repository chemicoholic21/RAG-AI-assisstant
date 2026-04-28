"""
Embedding generation using sentence-transformers.

WHY sentence-transformers over OpenAI embeddings:
1. No API costs - runs locally
2. Lower latency - no network round trip
3. Privacy - documents never leave the server
4. Predictable performance - no rate limits

WHY all-MiniLM-L6-v2 as default:
1. Good balance of speed and quality (384 dimensions)
2. Optimized for semantic similarity tasks
3. Small model size (~80MB) - fast loading
4. Well-tested in production RAG systems
"""

from typing import List, Optional
from sentence_transformers import SentenceTransformer
import numpy as np

from app.config import get_settings
from app.utils.logger import logger
from app.utils.metrics import track_latency


class EmbeddingService:
    """
    Service for generating embeddings using sentence-transformers.

    Implements singleton pattern to avoid loading model multiple times.
    Provides both single and batch embedding methods.
    """

    _instance: Optional["EmbeddingService"] = None
    _model: Optional[SentenceTransformer] = None

    def __new__(cls) -> "EmbeddingService":
        """Singleton pattern - reuse the same instance and model."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        """Initialize the embedding model if not already loaded."""
        if EmbeddingService._model is None:
            self._load_model()

    def _load_model(self) -> None:
        """Load the sentence-transformer model."""
        settings = get_settings()
        model_name = settings.EMBEDDING_MODEL

        logger.info(
            f"Loading embedding model: {model_name}",
            event_type="model_loading",
            model_name=model_name
        )

        try:
            EmbeddingService._model = SentenceTransformer(model_name)

            # Get model info for logging
            embedding_dim = EmbeddingService._model.get_embedding_dimension()

            logger.info(
                f"Embedding model loaded successfully",
                event_type="model_loaded",
                model_name=model_name,
                embedding_dimension=embedding_dim
            )
        except Exception as e:
            logger.error(
                f"Failed to load embedding model: {str(e)}",
                event_type="model_load_error",
                model_name=model_name,
                error=str(e)
            )
            raise

    @property
    def model(self) -> SentenceTransformer:
        """Get the loaded model."""
        if EmbeddingService._model is None:
            self._load_model()
        return EmbeddingService._model

    @property
    def embedding_dimension(self) -> int:
        """Get the embedding dimension of the model."""
        return self.model.get_embedding_dimension()

    def embed_single(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.

        Args:
            text: The text to embed

        Returns:
            List of floats representing the embedding vector
        """
        # Normalize and clean text
        text = text.strip()
        if not text:
            raise ValueError("Cannot embed empty text")

        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.tolist()

    def embed_batch(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """
        Generate embeddings for a batch of texts.

        WHY batch processing:
        1. Much more efficient than one-at-a-time
        2. GPU utilization (if available) is optimized
        3. Reduces overhead per embedding

        Args:
            texts: List of texts to embed
            batch_size: Number of texts to process at once (default 32)

        Returns:
            List of embedding vectors
        """
        if not texts:
            return []

        # Clean texts
        cleaned_texts = [t.strip() for t in texts]

        # Validate no empty texts
        for i, text in enumerate(cleaned_texts):
            if not text:
                raise ValueError(f"Empty text at index {i}")

        logger.debug(
            f"Generating embeddings for {len(texts)} texts",
            event_type="embedding_batch",
            batch_size=len(texts)
        )

        # Generate embeddings in batch
        # show_progress_bar=False to avoid cluttering logs
        embeddings = self.model.encode(
            cleaned_texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True
        )

        return embeddings.tolist()

    def is_loaded(self) -> bool:
        """Check if the model is loaded."""
        return EmbeddingService._model is not None


# Convenience functions for module-level access
_embedding_service: Optional[EmbeddingService] = None


def get_embedding_service() -> EmbeddingService:
    """Get the singleton embedding service instance."""
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService()
    return _embedding_service


def embed_single(text: str) -> List[float]:
    """Convenience function to embed a single text."""
    return get_embedding_service().embed_single(text)


def embed_batch(texts: List[str], batch_size: int = 32) -> List[List[float]]:
    """Convenience function to embed a batch of texts."""
    return get_embedding_service().embed_batch(texts, batch_size)
