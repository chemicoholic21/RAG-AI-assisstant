"""
Query/response caching system.

WHY exact-match cache over semantic cache:
Exact-match chosen over semantic cache for predictability at this scope.

1. PREDICTABILITY: Same query always returns same cached result
   - Semantic cache with cosine threshold can return "similar but wrong" results
   - Example: "pricing for enterprise" vs "pricing for starter" might match semantically
     but have completely different answers

2. SIMPLICITY: No embedding computation needed for cache lookup
   - Semantic cache requires embedding the query on every request
   - Exact-match is O(1) hash lookup

3. CORRECTNESS: No risk of returning stale related answers
   - Semantic similarity doesn't guarantee answer correctness
   - User asking slightly different question deserves fresh answer

4. DEBUGGABILITY: Easy to understand why cache hit/miss occurred
   - "Query matched exactly" vs "Query was 0.92 similar"

MULTI-TENANT SAFETY:
Cache keys include optional user_id and tenant_id to prevent cross-user/tenant
data leakage. In a multi-tenant environment, always provide these identifiers
to scope cache entries per user/tenant.

Production improvement:
- Semantic cache with cosine threshold (e.g., 0.98) for near-duplicates
- Would need careful tuning to avoid returning wrong answers
- Redis for distributed caching across multiple instances
"""

import hashlib
import time
from typing import Optional, Dict, Any
from dataclasses import dataclass, field
from threading import Lock

from app.config import get_settings
from app.api.models import QueryResponse
from app.utils.logger import logger
from app.utils.metrics import record_cache_hit, record_cache_miss


@dataclass
class CacheEntry:
    """
    A cached response with metadata.

    Attributes:
        response: The cached QueryResponse
        created_at: Timestamp when the entry was created
        hit_count: Number of times this entry has been retrieved
    """
    response: QueryResponse
    created_at: float
    hit_count: int = 0


class QueryCache:
    """
    In-memory exact-match cache for query responses.

    Features:
    - SHA256 hash of normalized query as key
    - TTL-based expiration
    - Thread-safe operations
    - Hit/miss metrics tracking
    """

    def __init__(self):
        settings = get_settings()
        self.ttl_seconds = settings.CACHE_TTL
        self._cache: Dict[str, CacheEntry] = {}
        self._lock = Lock()

    def _normalize_query(self, query: str) -> str:
        """
        Normalize query text for cache key generation.

        Normalization:
        - Lowercase
        - Strip whitespace
        - Collapse multiple spaces

        WHY normalize:
        "What is pricing?" and "what is pricing?" should hit same cache entry.
        Minor formatting differences shouldn't cause cache misses.

        NOTE: This only normalizes the query string. User/tenant context
        must still be included in the cache key to avoid cross-user leakage.
        """
        normalized = query.lower().strip()
        normalized = " ".join(normalized.split())  # Collapse whitespace
        return normalized

    def _generate_key(
        self,
        query: str,
        user_id: Optional[str] = None,
        tenant_id: Optional[str] = None
    ) -> str:
        """
        Generate cache key that is safe for multi-tenant environments.

        The cache key is scoped by (tenant_id, user_id, normalized_query) so that:
        - Different tenants never see each other's cached responses
        - Different users within a tenant can be isolated when needed
        - The same user asking the same question gets cached results

        Uses SHA256 for:
        - Fixed-length keys regardless of query length
        - No collision risk in practice
        - Fast computation

        Args:
            query: The user's query
            user_id: Optional user identifier for user-scoped caching
            tenant_id: Optional tenant identifier for tenant-scoped caching

        Returns:
            SHA256 hash of the scoped cache key
        """
        normalized = self._normalize_query(query)

        # Build scoped key parts
        parts = []
        if tenant_id:
            parts.append(f"tenant:{tenant_id}")
        if user_id:
            parts.append(f"user:{user_id}")
        parts.append(f"q:{normalized}")

        scoped_key = "|".join(parts)
        return hashlib.sha256(scoped_key.encode()).hexdigest()

    def _is_expired(self, entry: CacheEntry) -> bool:
        """Check if a cache entry has expired."""
        age = time.time() - entry.created_at
        return age > self.ttl_seconds

    def _cleanup_expired(self) -> int:
        """
        Remove expired entries from cache.

        Called periodically to prevent memory growth.
        Returns the number of entries removed.
        """
        expired_keys = [
            key for key, entry in self._cache.items()
            if self._is_expired(entry)
        ]

        for key in expired_keys:
            del self._cache[key]

        if expired_keys:
            logger.debug(
                f"Cleaned up {len(expired_keys)} expired cache entries",
                event_type="cache_cleanup",
                removed_count=len(expired_keys)
            )

        return len(expired_keys)

    def get(
        self,
        query: str,
        user_id: Optional[str] = None,
        tenant_id: Optional[str] = None
    ) -> Optional[QueryResponse]:
        """
        Retrieve a cached response for a query.

        Args:
            query: The user's query
            user_id: Optional user identifier for user-scoped caching
            tenant_id: Optional tenant identifier for tenant-scoped caching

        Returns:
            Cached QueryResponse if found and not expired, None otherwise
        """
        key = self._generate_key(query, user_id, tenant_id)

        with self._lock:
            entry = self._cache.get(key)

            if entry is None:
                record_cache_miss()
                return None

            if self._is_expired(entry):
                del self._cache[key]
                record_cache_miss()
                logger.debug(
                    "Cache entry expired",
                    event_type="cache_expired",
                    query_preview=query[:50]
                )
                return None

            # Cache hit
            entry.hit_count += 1
            record_cache_hit()

            logger.info(
                "Cache hit",
                event_type="cache_hit",
                query_preview=query[:50],
                hit_count=entry.hit_count
            )

            return entry.response

    def set(
        self,
        query: str,
        response: QueryResponse,
        user_id: Optional[str] = None,
        tenant_id: Optional[str] = None
    ) -> None:
        """
        Cache a response for a query.

        Args:
            query: The user's query
            response: The response to cache
            user_id: Optional user identifier for user-scoped caching
            tenant_id: Optional tenant identifier for tenant-scoped caching
        """
        key = self._generate_key(query, user_id, tenant_id)

        with self._lock:
            self._cache[key] = CacheEntry(
                response=response,
                created_at=time.time(),
                hit_count=0
            )

            # Periodic cleanup - run every 100 sets
            if len(self._cache) % 100 == 0:
                self._cleanup_expired()

        logger.debug(
            "Response cached",
            event_type="cache_set",
            query_preview=query[:50],
            cache_size=len(self._cache)
        )

    def invalidate(
        self,
        query: str,
        user_id: Optional[str] = None,
        tenant_id: Optional[str] = None
    ) -> bool:
        """
        Remove a specific query from the cache.

        Args:
            query: The query to invalidate
            user_id: Optional user identifier for user-scoped caching
            tenant_id: Optional tenant identifier for tenant-scoped caching

        Returns:
            True if entry was removed, False if not found
        """
        key = self._generate_key(query, user_id, tenant_id)

        with self._lock:
            if key in self._cache:
                del self._cache[key]
                logger.debug(
                    "Cache entry invalidated",
                    event_type="cache_invalidate",
                    query_preview=query[:50]
                )
                return True
            return False

    def clear(self) -> int:
        """
        Clear all cache entries.

        Returns:
            Number of entries cleared
        """
        with self._lock:
            count = len(self._cache)
            self._cache.clear()

        logger.info(
            "Cache cleared",
            event_type="cache_clear",
            entries_cleared=count
        )

        return count

    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        with self._lock:
            total_entries = len(self._cache)
            total_hits = sum(e.hit_count for e in self._cache.values())

            # Calculate average age
            now = time.time()
            ages = [now - e.created_at for e in self._cache.values()]
            avg_age = sum(ages) / len(ages) if ages else 0

        return {
            "total_entries": total_entries,
            "total_hits": total_hits,
            "avg_age_seconds": round(avg_age, 2),
            "ttl_seconds": self.ttl_seconds
        }


# Singleton instance
_cache: Optional[QueryCache] = None


def get_cache() -> QueryCache:
    """Get the singleton cache instance."""
    global _cache
    if _cache is None:
        _cache = QueryCache()
    return _cache


def cache_get(
    query: str,
    user_id: Optional[str] = None,
    tenant_id: Optional[str] = None
) -> Optional[QueryResponse]:
    """
    Convenience function to get from cache.

    Args:
        query: The user's query
        user_id: Optional user identifier for user-scoped caching
        tenant_id: Optional tenant identifier for tenant-scoped caching

    Returns:
        Cached QueryResponse if found and not expired, None otherwise
    """
    return get_cache().get(query, user_id, tenant_id)


def cache_set(
    query: str,
    response: QueryResponse,
    user_id: Optional[str] = None,
    tenant_id: Optional[str] = None
) -> None:
    """
    Convenience function to set in cache.

    Args:
        query: The user's query
        response: The response to cache
        user_id: Optional user identifier for user-scoped caching
        tenant_id: Optional tenant identifier for tenant-scoped caching
    """
    get_cache().set(query, response, user_id, tenant_id)
