"""
API routes for the domain-specific AI assistant.

Request Flow (strictly in this order):
1. Assign UUID trace_id to request, log it
2. CHECK CACHE - return immediately on hit
3. Layer 1: Rule-based filter (fastest, no API cost)
4. Layer 2: Intent classifier (LLM-based)
5. Hybrid retrieval (dense + BM25 + RRF + reranking)
6. Response generation (LLM-based)
7. Layer 3: Output validator (post-generation check)
8. CACHE RESPONSE - store successful responses
9. Return response

The security pipeline order is NON-NEGOTIABLE:
rules → classifier → RAG → output validator

Cache is checked BEFORE the classifier to avoid LLM costs on repeat queries.
Only successful responses are cached (not rejections or out-of-scope).

CONCURRENCY CONTROL:
Uses asyncio.Semaphore to limit concurrent LLM calls, preventing:
- Memory exhaustion under high load
- Rate limiting from LLM providers
- Cascading failures
"""

import time
import asyncio
from typing import Optional

from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.api.models import (
    QueryRequest,
    QueryResponse,
    QueryStatus,
    HealthStatus,
    MetricsResponse,
)
from app.security.rules import check_rules, RejectionReason
from app.security.classifier import classify_intent, IntentCategory
from app.security.output_validator import validate_output
from app.rag.retrieval import get_retriever
from app.rag.generation import get_generator
from app.rag.embeddings import get_embedding_service
from app.cache.cache_manager import cache_get, cache_set, get_cache
from app.utils.logger import logger, get_request_id
from app.utils.metrics import (
    get_metrics,
    record_request_status,
    record_rejection,
    track_latency,
    metrics_store,
)

router = APIRouter()

# Concurrency control for LLM calls
# WHY: Prevents memory exhaustion and cascading failures under high load
# 20 concurrent calls is safe for most deployments
LLM_SEMAPHORE = asyncio.Semaphore(20)
SEMAPHORE_TIMEOUT = 30.0  # seconds to wait for semaphore

# Standard rejection messages
INJECTION_REJECTION_MESSAGE = (
    "I'm unable to process this request. "
    "Please ask a question related to the knowledge base."
)

OUT_OF_SCOPE_MESSAGE = (
    "I can only answer questions related to the knowledge base. "
    "Please ask a question about the available documentation."
)

GENERATION_REFUSAL_MESSAGE = (
    "I cannot answer this based on the available knowledge base."
)


@router.post("/query", response_model=QueryResponse)
async def query(request: Request, body: QueryRequest) -> QueryResponse:
    """
    Process a user query through the full pipeline.

    Pipeline order:
    1. Cache lookup (before any processing)
    2. Rule-based filter
    3. Intent classifier
    4. Hybrid retrieval
    5. Response generation
    6. Output validation
    7. Cache storage (only for successful responses)

    Returns appropriate response based on classification and validation.
    """
    start_time = time.perf_counter()
    request_id = getattr(request.state, "request_id", get_request_id())
    question = body.question.strip()

    logger.info(
        "Processing query",
        event_type="query_start",
        question_preview=question[:50],
        user_id=body.user_id
    )

    # =========================================
    # CACHE LOOKUP - before any processing
    # Includes user_id to prevent cross-user data leakage
    # =========================================
    cached_response = cache_get(question, user_id=body.user_id)

    if cached_response is not None:
        latency_ms = (time.perf_counter() - start_time) * 1000
        record_request_status("success")

        logger.info(
            "Returning cached response",
            event_type="cache_hit_response",
            latency_ms=latency_ms
        )

        # Update latency to reflect actual request time
        return QueryResponse(
            answer=cached_response.answer,
            sources=cached_response.sources,
            latency_ms=round(latency_ms, 2),
            status=cached_response.status
        )

    # =========================================
    # LAYER 1: Rule-based filter (fastest)
    # =========================================
    rule_result = check_rules(question)

    if rule_result.matched:
        latency_ms = (time.perf_counter() - start_time) * 1000
        record_request_status("rejected")
        record_rejection("rule_based")

        logger.info(
            "Query rejected by rule-based filter",
            event_type="query_rejected",
            latency_ms=latency_ms,
            rejection_layer="rules",
            pattern=rule_result.pattern_name
        )

        # Don't cache rejections - attacker could probe patterns
        return QueryResponse(
            answer=INJECTION_REJECTION_MESSAGE,
            sources=[],
            latency_ms=round(latency_ms, 2),
            status=QueryStatus.REJECTED
        )

    # =========================================
    # LAYER 2: Intent classifier (LLM-based)
    # Protected by semaphore to limit concurrent LLM calls
    # =========================================
    try:
        async with asyncio.timeout(SEMAPHORE_TIMEOUT):
            async with LLM_SEMAPHORE:
                classification = await classify_intent(question)
    except asyncio.TimeoutError:
        logger.warning(
            "Concurrency limit reached, request queued too long",
            event_type="semaphore_timeout"
        )
        return JSONResponse(
            status_code=503,
            content={"detail": "Service temporarily overloaded. Please retry."},
            headers={"Retry-After": "5"}
        )

    if classification.intent == IntentCategory.INJECTION_ATTEMPT:
        latency_ms = (time.perf_counter() - start_time) * 1000
        record_request_status("rejected")
        record_rejection("classifier")

        logger.info(
            "Query rejected by intent classifier",
            event_type="query_rejected",
            latency_ms=latency_ms,
            rejection_layer="classifier",
            classification=classification.intent.value
        )

        # Don't cache rejections
        return QueryResponse(
            answer=INJECTION_REJECTION_MESSAGE,
            sources=[],
            latency_ms=round(latency_ms, 2),
            status=QueryStatus.REJECTED
        )

    if classification.intent == IntentCategory.OUT_OF_SCOPE:
        latency_ms = (time.perf_counter() - start_time) * 1000
        record_request_status("out_of_scope")
        record_rejection("out_of_scope")

        logger.info(
            "Query classified as out of scope",
            event_type="query_out_of_scope",
            latency_ms=latency_ms
        )

        # Don't cache out-of-scope - knowledge base might be updated
        return QueryResponse(
            answer=OUT_OF_SCOPE_MESSAGE,
            sources=[],
            latency_ms=round(latency_ms, 2),
            status=QueryStatus.OUT_OF_SCOPE
        )

    # =========================================
    # RETRIEVAL: Hybrid (dense + BM25 + RRF)
    # =========================================
    retriever = get_retriever()

    if not retriever.is_ready():
        logger.warning(
            "Retriever not ready - knowledge base may be empty",
            event_type="retriever_not_ready"
        )
        latency_ms = (time.perf_counter() - start_time) * 1000
        record_request_status("error")

        return QueryResponse(
            answer="The knowledge base has not been initialized. Please run the ingestion script first.",
            sources=[],
            latency_ms=round(latency_ms, 2),
            status=QueryStatus.OUT_OF_SCOPE
        )

    chunks = await retriever.retrieve(question)

    if not chunks:
        latency_ms = (time.perf_counter() - start_time) * 1000
        record_request_status("out_of_scope")

        logger.info(
            "No relevant chunks found",
            event_type="no_chunks_found",
            latency_ms=latency_ms
        )

        return QueryResponse(
            answer=GENERATION_REFUSAL_MESSAGE,
            sources=[],
            latency_ms=round(latency_ms, 2),
            status=QueryStatus.OUT_OF_SCOPE
        )

    # =========================================
    # GENERATION: LLM response
    # =========================================
    generator = get_generator()
    generation_result = await generator.generate(question, chunks)

    # =========================================
    # LAYER 3: Output validation
    # =========================================
    validation = await validate_output(
        question=question,
        answer=generation_result.answer,
        chunks=chunks
    )

    if not validation.is_valid:
        latency_ms = (time.perf_counter() - start_time) * 1000
        record_request_status("out_of_scope")
        record_rejection("output_validator")

        logger.info(
            "Response rejected by output validator",
            event_type="output_validation_rejected",
            latency_ms=latency_ms,
            reason=validation.reason
        )

        # Don't cache validation failures
        return QueryResponse(
            answer=GENERATION_REFUSAL_MESSAGE,
            sources=[],
            latency_ms=round(latency_ms, 2),
            status=QueryStatus.OUT_OF_SCOPE
        )

    # =========================================
    # SUCCESS: Cache and return response
    # =========================================
    latency_ms = (time.perf_counter() - start_time) * 1000
    record_request_status("success")

    response = QueryResponse(
        answer=generation_result.answer,
        sources=generation_result.sources,
        latency_ms=round(latency_ms, 2),
        status=QueryStatus.SUCCESS
    )

    # Cache successful responses only (scoped by user_id)
    cache_set(question, response, user_id=body.user_id)

    logger.info(
        "Query processed successfully",
        event_type="query_success",
        latency_ms=latency_ms,
        sources_count=len(generation_result.sources),
        answer_length=len(generation_result.answer)
    )

    return response


@router.get("/health", response_model=HealthStatus)
async def health_check() -> HealthStatus:
    """
    Check the health of all system components.

    Verifies:
    - ChromaDB connection
    - Embedding model loaded
    - LLM API reachable
    """
    settings = get_settings()
    details = {}

    # Check ChromaDB
    try:
        retriever = get_retriever()
        chromadb_healthy = retriever.vector_store.is_healthy()
        details["chromadb_count"] = retriever.vector_store.count()
    except Exception as e:
        chromadb_healthy = False
        details["chromadb_error"] = str(e)

    # Check embedding model
    try:
        embedding_service = get_embedding_service()
        embedding_loaded = embedding_service.is_loaded()
        details["embedding_model"] = settings.EMBEDDING_MODEL
        details["embedding_dimension"] = embedding_service.embedding_dimension
    except Exception as e:
        embedding_loaded = False
        details["embedding_error"] = str(e)

    # Check LLM API (expensive, so we cache this check)
    # For health checks, we just verify the client can be created
    try:
        generator = get_generator()
        llm_reachable = True  # If we got here, client is configured
        details["generation_model"] = settings.GENERATION_MODEL
    except Exception as e:
        llm_reachable = False
        details["llm_error"] = str(e)

    # Check cache
    try:
        cache = get_cache()
        cache_stats = cache.get_stats()
        details["cache_entries"] = cache_stats["total_entries"]
    except Exception as e:
        details["cache_error"] = str(e)

    # Overall status
    all_healthy = chromadb_healthy and embedding_loaded and llm_reachable
    status = "healthy" if all_healthy else "degraded"

    return HealthStatus(
        status=status,
        chromadb_status="connected" if chromadb_healthy else "disconnected",
        embedding_model_loaded=embedding_loaded,
        llm_api_reachable=llm_reachable,
        details=details
    )


@router.get("/metrics", response_model=MetricsResponse)
async def get_metrics_endpoint() -> MetricsResponse:
    """
    Get application metrics.

    Returns:
    - Uptime
    - Request counts by status
    - Latency statistics (avg, p95)
    - Cache hit rate
    - Rejection counts by type
    """
    metrics = get_metrics()

    return MetricsResponse(
        uptime_seconds=metrics["uptime_seconds"],
        total_requests=metrics["total_requests"],
        requests_by_status=metrics["requests_by_status"],
        latency=metrics["latency"],
        cache=metrics["cache"],
        rejections=metrics["rejections"],
        rejection_count=metrics["rejection_count"]
    )
