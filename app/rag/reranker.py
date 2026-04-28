"""
Neural reranker using cross-encoder for improved retrieval precision.

WHY RERANKING:
Hybrid retrieval (dense + BM25 + RRF) produces good recall but imprecise ranking.
A cross-encoder reranker scores each (query, document) pair jointly, providing
much better precision than bi-encoder similarity or BM25.

ARCHITECTURE:
1. Hybrid retrieval returns 30-50 candidate chunks (high recall)
2. Cross-encoder reranks all candidates by relevance to query
3. Top 5-7 chunks go to LLM context (high precision)

This two-stage approach gives us:
- Recall of hybrid retrieval (catches both semantic and keyword matches)
- Precision of cross-encoder (accurate relevance scoring)

MODEL CHOICE:
BAAI/bge-reranker-base chosen for:
- Good balance of quality vs speed
- Multilingual support
- Apache 2.0 license
- ~400ms for 30 candidates on CPU

Production improvement: Use bge-reranker-v2-m3 for higher quality,
or distill to smaller model for lower latency.
"""

from typing import List, Optional, Tuple
from dataclasses import dataclass

from app.config import get_settings
from app.utils.logger import logger
from app.utils.metrics import track_latency


@dataclass
class RerankResult:
    """Result of reranking with score."""
    text: str
    raw_text: str
    metadata: dict
    original_score: float  # From hybrid retrieval
    rerank_score: float    # From cross-encoder
    original_rank: int
    rerank_rank: int


class CrossEncoderReranker:
    """
    Cross-encoder reranker using sentence-transformers.

    Cross-encoders score (query, document) pairs jointly, providing
    more accurate relevance scores than bi-encoders at the cost of
    not being able to pre-compute document embeddings.

    This is why we use it as a second stage after retrieval:
    - Stage 1 (retrieval): Fast bi-encoder + BM25 for recall
    - Stage 2 (rerank): Slow cross-encoder for precision
    """

    def __init__(self):
        settings = get_settings()
        self.model_name = getattr(settings, 'RERANKER_MODEL', 'BAAI/bge-reranker-base')
        self.top_k = getattr(settings, 'RERANK_TOP_K', 5)
        self._model = None

    @property
    def model(self):
        """Lazy load the cross-encoder model."""
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder

                logger.info(
                    f"Loading cross-encoder reranker: {self.model_name}",
                    event_type="reranker_loading"
                )

                self._model = CrossEncoder(
                    self.model_name,
                    max_length=512,  # Truncate long passages
                    device='cpu'     # Use CPU for portability
                )

                logger.info(
                    f"Cross-encoder loaded successfully",
                    event_type="reranker_loaded"
                )

            except ImportError:
                logger.warning(
                    "sentence-transformers CrossEncoder not available, reranking disabled",
                    event_type="reranker_unavailable"
                )
                return None
            except Exception as e:
                logger.error(
                    f"Failed to load reranker: {str(e)}",
                    event_type="reranker_load_error",
                    error=str(e)
                )
                return None

        return self._model

    def is_available(self) -> bool:
        """Check if reranker is available."""
        return self.model is not None

    @track_latency("reranking")
    def rerank(
        self,
        query: str,
        chunks: List,  # List of RetrievedChunk
        top_k: Optional[int] = None
    ) -> List:
        """
        Rerank chunks using cross-encoder.

        Args:
            query: The user's query
            chunks: List of RetrievedChunk from hybrid retrieval
            top_k: Number of top chunks to return (default: self.top_k)

        Returns:
            Reranked list of RetrievedChunk objects
        """
        if not chunks:
            return []

        top_k = top_k or self.top_k

        # If reranker unavailable, return original ranking
        if not self.is_available():
            logger.debug(
                "Reranker unavailable, using original ranking",
                event_type="rerank_skipped"
            )
            return chunks[:top_k]

        # Prepare (query, passage) pairs for cross-encoder
        pairs = [(query, chunk.text) for chunk in chunks]

        try:
            # Get relevance scores from cross-encoder
            scores = self.model.predict(
                pairs,
                show_progress_bar=False,
                batch_size=32
            )

            # Combine chunks with scores
            scored_chunks = list(zip(chunks, scores))

            # Sort by rerank score (descending)
            scored_chunks.sort(key=lambda x: x[1], reverse=True)

            # Take top_k
            reranked = []
            for new_rank, (chunk, rerank_score) in enumerate(scored_chunks[:top_k]):
                # Update chunk with rerank info (create new to preserve immutability)
                # We'll add rerank metadata to the existing chunk
                chunk.rerank_score = float(rerank_score)
                chunk.rerank_rank = new_rank + 1
                reranked.append(chunk)

            logger.info(
                f"Reranked {len(chunks)} chunks, returning top {len(reranked)}",
                event_type="rerank_complete",
                input_count=len(chunks),
                output_count=len(reranked),
                top_score=float(scores[0]) if len(scores) > 0 else None
            )

            return reranked

        except Exception as e:
            logger.error(
                f"Reranking failed: {str(e)}, using original ranking",
                event_type="rerank_error",
                error=str(e)
            )
            return chunks[:top_k]


# Singleton instance
_reranker: Optional[CrossEncoderReranker] = None


def get_reranker() -> CrossEncoderReranker:
    """Get the singleton reranker instance."""
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoderReranker()
    return _reranker


def rerank_chunks(query: str, chunks: List, top_k: Optional[int] = None) -> List:
    """Convenience function to rerank chunks."""
    return get_reranker().rerank(query, chunks, top_k)
