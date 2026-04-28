"""
Pydantic models for API request/response validation.

WHY Pydantic models:
1. Automatic request validation with clear error messages
2. Response serialization with type safety
3. OpenAPI schema generation for documentation
4. Consistent data structures across the application
"""

from pydantic import BaseModel, Field
from typing import List, Optional
from enum import Enum


class QueryStatus(str, Enum):
    """Status of a query response."""
    SUCCESS = "success"
    REJECTED = "rejected"  # Security rejection (injection attempt)
    OUT_OF_SCOPE = "out_of_scope"  # Query outside domain


class QueryRequest(BaseModel):
    """Request body for the /query endpoint."""
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The user's question to be answered from the knowledge base"
    )
    user_id: Optional[str] = Field(
        None,
        max_length=100,
        description="Optional user identifier for tracking and analytics"
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "question": "What are the main features of the product?",
                    "user_id": "user_123"
                }
            ]
        }
    }


class SourceChunk(BaseModel):
    """A source chunk used in generating the response."""
    source_file: str = Field(..., description="The source document filename")
    chunk_index: int = Field(..., description="Index of the chunk within the document")
    section_heading: Optional[str] = Field(None, description="Section heading if available")
    relevance_score: float = Field(..., description="Relevance score from retrieval")


class QueryResponse(BaseModel):
    """Response body for the /query endpoint."""
    answer: str = Field(..., description="The generated answer or rejection message")
    sources: List[str] = Field(
        default_factory=list,
        description="List of source documents used in the answer"
    )
    latency_ms: float = Field(..., description="Total processing time in milliseconds")
    status: QueryStatus = Field(..., description="Status of the query processing")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "answer": "The main features include...",
                    "sources": ["product_guide.pdf", "features.md"],
                    "latency_ms": 1234.56,
                    "status": "success"
                }
            ]
        }
    }


class HealthStatus(BaseModel):
    """Response body for the /health endpoint."""
    status: str = Field(..., description="Overall health status")
    chromadb_status: str = Field(..., description="ChromaDB connection status")
    embedding_model_loaded: bool = Field(..., description="Whether embedding model is loaded")
    llm_api_reachable: bool = Field(..., description="Whether Anthropic API is reachable")
    details: Optional[dict] = Field(None, description="Additional health check details")


class MetricsResponse(BaseModel):
    """Response body for the /metrics endpoint."""
    uptime_seconds: float = Field(..., description="Server uptime in seconds")
    total_requests: int = Field(..., description="Total number of requests processed")
    requests_by_status: dict = Field(..., description="Request counts by status")
    latency: dict = Field(..., description="Latency statistics by operation")
    cache: dict = Field(..., description="Cache statistics")
    rejections: dict = Field(..., description="Rejection counts by type")
    rejection_count: int = Field(..., description="Total rejection count")
