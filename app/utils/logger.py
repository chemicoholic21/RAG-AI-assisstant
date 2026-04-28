"""
Structured JSON logging module.

WHY structured JSON logging:
1. Machine-parseable logs for aggregation tools (ELK, CloudWatch, Datadog)
2. Consistent format across all log entries
3. Easy correlation via request_id
4. Latency tracking built-in for performance monitoring
"""

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Optional, Any
from contextvars import ContextVar
from uuid import uuid4

# Context variable to store request_id across async calls
# WHY ContextVar: Thread-safe and async-safe storage for request-scoped data
request_id_ctx: ContextVar[str] = ContextVar("request_id", default="")


class JSONFormatter(logging.Formatter):
    """
    Custom formatter that outputs logs as JSON objects.

    Every log entry contains:
    - timestamp: ISO 8601 format in UTC
    - request_id: Correlation ID for request tracing
    - event_type: Category of the log event
    - level: Log level (INFO, WARNING, ERROR, etc.)
    - message: Human-readable message
    - latency_ms: Optional execution time for performance tracking
    - Additional context fields as needed
    """

    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "request_id": getattr(record, "request_id", request_id_ctx.get() or "system"),
            "event_type": getattr(record, "event_type", "general"),
            "level": record.levelname,
            "message": record.getMessage(),
        }

        # Add latency_ms if present
        if hasattr(record, "latency_ms"):
            log_entry["latency_ms"] = record.latency_ms

        # Add any extra fields passed to the logger
        if hasattr(record, "extra_fields") and record.extra_fields:
            log_entry.update(record.extra_fields)

        return json.dumps(log_entry)


class StructuredLogger:
    """
    Wrapper around Python's logging module that enforces structured logging.

    Provides convenience methods for common log events with automatic
    context injection (request_id, event_type, latency).
    """

    def __init__(self, name: str = "domain_assistant"):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.DEBUG)

        # Remove existing handlers to avoid duplicates
        self.logger.handlers = []

        # Add JSON formatter to stdout handler
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JSONFormatter())
        self.logger.addHandler(handler)

        # Prevent propagation to root logger
        self.logger.propagate = False

    def _log(
        self,
        level: int,
        message: str,
        event_type: str = "general",
        latency_ms: Optional[float] = None,
        request_id: Optional[str] = None,
        **extra_fields: Any
    ) -> None:
        """Internal method to create structured log entries."""
        extra = {
            "event_type": event_type,
            "extra_fields": extra_fields if extra_fields else None,
        }

        if latency_ms is not None:
            extra["latency_ms"] = round(latency_ms, 2)

        if request_id:
            extra["request_id"] = request_id

        self.logger.log(level, message, extra=extra)

    def info(
        self,
        message: str,
        event_type: str = "general",
        latency_ms: Optional[float] = None,
        **extra_fields: Any
    ) -> None:
        """Log an info-level event."""
        self._log(logging.INFO, message, event_type, latency_ms, **extra_fields)

    def warning(
        self,
        message: str,
        event_type: str = "general",
        latency_ms: Optional[float] = None,
        **extra_fields: Any
    ) -> None:
        """Log a warning-level event."""
        self._log(logging.WARNING, message, event_type, latency_ms, **extra_fields)

    def error(
        self,
        message: str,
        event_type: str = "general",
        latency_ms: Optional[float] = None,
        **extra_fields: Any
    ) -> None:
        """Log an error-level event."""
        self._log(logging.ERROR, message, event_type, latency_ms, **extra_fields)

    def debug(
        self,
        message: str,
        event_type: str = "general",
        latency_ms: Optional[float] = None,
        **extra_fields: Any
    ) -> None:
        """Log a debug-level event."""
        self._log(logging.DEBUG, message, event_type, latency_ms, **extra_fields)

    def security_warning(
        self,
        message: str,
        query: str,
        detection_type: str,
        **extra_fields: Any
    ) -> None:
        """Log a security-related warning with full query for audit."""
        self._log(
            logging.WARNING,
            message,
            event_type="security",
            query=query,
            detection_type=detection_type,
            **extra_fields
        )


def generate_request_id() -> str:
    """Generate a unique request ID for tracing."""
    return str(uuid4())


def set_request_id(request_id: str) -> None:
    """Set the request ID in context for the current async context."""
    request_id_ctx.set(request_id)


def get_request_id() -> str:
    """Get the current request ID from context."""
    return request_id_ctx.get() or "unknown"


# Global logger instance
logger = StructuredLogger()
