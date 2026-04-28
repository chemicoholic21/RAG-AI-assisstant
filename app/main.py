# FastAPI app with rate limiting and request tracking.

from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
from collections import defaultdict
import time
import asyncio

from app.config import get_settings
from app.api.routes import router
from app.utils.logger import logger, generate_request_id, set_request_id
from app.utils.metrics import metrics_store


# TODO: swap for Redis-based limiter before prod (this won't work with multiple workers)
class RateLimiter:
    """In-memory rate limiter. Per-IP, sliding window."""

    def __init__(self, requests_per_minute: int = 30, burst_limit: int = 10):
        self.requests_per_minute = requests_per_minute
        self.burst_limit = burst_limit
        self.requests: dict = defaultdict(list)  # IP -> list of timestamps
        self._lock = asyncio.Lock()

    async def is_allowed(self, client_ip: str) -> bool:
        now = time.time()
        window_start = now - 60  # 1 minute window

        async with self._lock:
            self.requests[client_ip] = [
                ts for ts in self.requests[client_ip]
                if ts > window_start
            ]

            if len(self.requests[client_ip]) >= self.requests_per_minute:
                return False

            # burst check - 5 second window
            burst_window = now - 5
            recent = sum(1 for ts in self.requests[client_ip] if ts > burst_window)
            if recent >= self.burst_limit:
                return False

            self.requests[client_ip].append(now)
            return True


rate_limiter = RateLimiter(requests_per_minute=60, burst_limit=15)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Domain-Specific AI Assistant", event_type="startup")
    settings = get_settings()
    logger.info(
        f"Configuration loaded",
        event_type="startup",
        embedding_model=settings.EMBEDDING_MODEL,
        generation_model=settings.GENERATION_MODEL,
        chunk_size=settings.CHUNK_SIZE
    )

    yield
    logger.info("Shutting down Domain-Specific AI Assistant", event_type="shutdown")


app = FastAPI(
    title="Domain-Specific AI Assistant",
    description="A RAG-based assistant with security layers for prompt injection detection",
    version="1.0.0",
    lifespan=lifespan
)

settings = get_settings()
cors_origins = getattr(settings, 'CORS_ORIGINS', ['http://localhost:3000'])
if cors_origins == ['*']:
    logger.warning(
        "CORS configured with wildcard origin - not recommended for production",
        event_type="security_warning"
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization", "X-Request-ID"],
)


@app.middleware("http")
async def request_middleware(request: Request, call_next):
    """Request tracking + rate limiting."""
    request_id = generate_request_id()
    set_request_id(request_id)
    request.state.request_id = request_id

    # handle X-Forwarded-For from proxies
    client_ip = request.headers.get("X-Forwarded-For", request.client.host if request.client else "unknown")
    if "," in client_ip:
        client_ip = client_ip.split(",")[0].strip()

    # only rate limit /query - other endpoints are cheap
    if request.url.path == "/query" and request.method == "POST":
        if not await rate_limiter.is_allowed(client_ip):
            logger.warning(
                f"Rate limit exceeded for {client_ip}",
                event_type="rate_limit_exceeded",
                client_ip=client_ip
            )
            return JSONResponse(
                status_code=429,
                content={
                    "detail": "Rate limit exceeded. Please try again later.",
                    "retry_after_seconds": 60
                },
                headers={"X-Request-ID": request_id, "Retry-After": "60"}
            )

    logger.info(
        f"Incoming request: {request.method} {request.url.path}",
        event_type="request_start",
        method=request.method,
        path=request.url.path,
        client_ip=client_ip
    )

    start_time = time.perf_counter()
    response = await call_next(request)
    latency_ms = (time.perf_counter() - start_time) * 1000

    logger.info(
        f"Request completed: {request.method} {request.url.path}",
        event_type="request_complete",
        latency_ms=latency_ms,
        status_code=response.status_code
    )

    response.headers["X-Request-ID"] = request_id

    return response


app.include_router(router)


@app.get("/")
async def root():
    return {
        "name": "Domain-Specific AI Assistant",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "metrics": "/metrics"
    }
