"""
Performance metrics collection and tracking.

WHY custom metrics over external tools (Prometheus, StatsD):
1. Zero external dependencies for this assignment scope
2. Simple in-memory storage suitable for single-instance deployment
3. Easy to extend to external backends later

Production improvement: Export metrics to Prometheus/Datadog for persistence
and alerting across multiple instances.
"""

import time
import asyncio
from functools import wraps
from typing import Callable, Any, Dict, List, Optional
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone

from app.utils.logger import logger, get_request_id


@dataclass
class MetricsStore:
    """
    In-memory storage for application metrics.

    Stores:
    - Latency measurements per operation
    - Request counts by status
    - Cache hit/miss counts
    - Rejection counts by type
    """

    latencies: Dict[str, List[float]] = field(default_factory=lambda: defaultdict(list))
    request_counts: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    cache_hits: int = 0
    cache_misses: int = 0
    rejections: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    start_time: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def record_latency(self, operation: str, latency_ms: float) -> None:
        """Record a latency measurement for an operation."""
        self.latencies[operation].append(latency_ms)
        # Keep only last 1000 measurements per operation to bound memory
        if len(self.latencies[operation]) > 1000:
            self.latencies[operation] = self.latencies[operation][-1000:]

    def record_request(self, status: str) -> None:
        """Record a request with its final status."""
        self.request_counts[status] += 1

    def record_cache_hit(self) -> None:
        """Record a cache hit."""
        self.cache_hits += 1

    def record_cache_miss(self) -> None:
        """Record a cache miss."""
        self.cache_misses += 1

    def record_rejection(self, rejection_type: str) -> None:
        """Record a rejection by type (rule_based, classifier, output_validator)."""
        self.rejections[rejection_type] += 1

    def get_latency_stats(self, operation: str) -> Dict[str, Optional[float]]:
        """Calculate latency statistics for an operation."""
        latencies = self.latencies.get(operation, [])
        if not latencies:
            return {"avg_ms": None, "p95_ms": None, "min_ms": None, "max_ms": None}

        sorted_latencies = sorted(latencies)
        p95_index = int(len(sorted_latencies) * 0.95)

        return {
            "avg_ms": round(sum(latencies) / len(latencies), 2),
            "p95_ms": round(sorted_latencies[min(p95_index, len(sorted_latencies) - 1)], 2),
            "min_ms": round(min(latencies), 2),
            "max_ms": round(max(latencies), 2),
        }

    def get_cache_hit_rate(self) -> Optional[float]:
        """Calculate cache hit rate as a percentage."""
        total = self.cache_hits + self.cache_misses
        if total == 0:
            return None
        return round((self.cache_hits / total) * 100, 2)

    def get_summary(self) -> Dict[str, Any]:
        """Get a full summary of all metrics."""
        total_requests = sum(self.request_counts.values())
        uptime_seconds = (datetime.now(timezone.utc) - self.start_time).total_seconds()

        return {
            "uptime_seconds": round(uptime_seconds, 0),
            "total_requests": total_requests,
            "requests_by_status": dict(self.request_counts),
            "latency": {
                "query_pipeline": self.get_latency_stats("query_pipeline"),
                "retrieval": self.get_latency_stats("retrieval"),
                "generation": self.get_latency_stats("generation"),
                "intent_classifier": self.get_latency_stats("intent_classifier"),
                "output_validator": self.get_latency_stats("output_validator"),
            },
            "cache": {
                "hits": self.cache_hits,
                "misses": self.cache_misses,
                "hit_rate_percent": self.get_cache_hit_rate(),
            },
            "rejections": dict(self.rejections),
            "rejection_count": sum(self.rejections.values()),
        }


# Global metrics store instance
metrics_store = MetricsStore()


def track_latency(operation: str) -> Callable:
    """
    Async decorator to track execution time of functions.

    WHY decorator pattern: Clean separation of metrics collection from business logic.
    Applied to key pipeline stages: query_pipeline, retrieval, generation.

    Usage:
        @track_latency("retrieval")
        async def retrieve_chunks(query: str) -> List[Chunk]:
            ...
    """

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            start_time = time.perf_counter()
            try:
                result = await func(*args, **kwargs)
                return result
            finally:
                elapsed_ms = (time.perf_counter() - start_time) * 1000
                metrics_store.record_latency(operation, elapsed_ms)
                logger.debug(
                    f"{operation} completed",
                    event_type="performance",
                    latency_ms=elapsed_ms,
                    operation=operation
                )

        @wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            start_time = time.perf_counter()
            try:
                result = func(*args, **kwargs)
                return result
            finally:
                elapsed_ms = (time.perf_counter() - start_time) * 1000
                metrics_store.record_latency(operation, elapsed_ms)
                logger.debug(
                    f"{operation} completed",
                    event_type="performance",
                    latency_ms=elapsed_ms,
                    operation=operation
                )

        # Return appropriate wrapper based on whether function is async
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator


def get_metrics() -> Dict[str, Any]:
    """Get the current metrics summary."""
    return metrics_store.get_summary()


def record_request_status(status: str) -> None:
    """Record the final status of a request."""
    metrics_store.record_request(status)


def record_cache_hit() -> None:
    """Record a cache hit."""
    metrics_store.record_cache_hit()


def record_cache_miss() -> None:
    """Record a cache miss."""
    metrics_store.record_cache_miss()


def record_rejection(rejection_type: str) -> None:
    """Record a rejection by type."""
    metrics_store.record_rejection(rejection_type)
