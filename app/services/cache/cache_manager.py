"""Multi-layer caching system with Redis and in-memory cache."""

import hashlib
import json
import time
from typing import Any, Optional

from cachetools import LRUCache, TTLCache
from loguru import logger
from redis.asyncio import Redis

from app.core.config import settings
from app.core.observability import ObservabilityContext


class CacheManager:
    """Multi-layer cache manager with Redis and in-memory caching."""

    def __init__(self):
        self.redis: Optional[Redis] = None
        
        # In-memory L1 cache (fast, limited size)
        self.memory_cache = LRUCache(maxsize=settings.cache_max_size)
        
        # In-memory TTL cache for query results
        self.query_cache = TTLCache(
            maxsize=1000, ttl=settings.query_cache_ttl
        )
        
        # Embedding cache (larger, longer TTL)
        self.embedding_cache = TTLCache(
            maxsize=5000, ttl=settings.embedding_cache_ttl
        )

    async def initialize(self) -> None:
        """Initialize Redis connection."""
        if settings.enable_cache:
            try:
                self.redis = Redis.from_url(
                    str(settings.redis_url),
                    max_connections=settings.redis_max_connections,
                    socket_timeout=settings.redis_socket_timeout,
                    socket_connect_timeout=settings.redis_socket_connect_timeout,
                    decode_responses=False,
                )
                # Test connection
                await self.redis.ping()
                logger.info("Redis cache initialized successfully")
            except Exception as e:
                logger.error(f"Failed to initialize Redis: {e}")
                self.redis = None

    async def close(self) -> None:
        """Close Redis connection."""
        if self.redis:
            await self.redis.close()
            logger.info("Redis connection closed")

    def _serialize(self, value: Any) -> bytes:
        """Serialize value for storage."""
        return json.dumps(value).encode()

    def _deserialize(self, value: bytes) -> Any:
        """Deserialize value from storage."""
        return json.loads(value.decode())

    async def get(
        self, key: str, use_memory_cache: bool = True
    ) -> Optional[Any]:
        """Get value from cache (L1 -> L2)."""
        with ObservabilityContext("cache_get", {"key": key[:50]}):
            # Try L1 (memory) cache first
            if use_memory_cache and key in self.memory_cache:
                logger.debug(f"L1 cache hit: {key[:50]}")
                return self.memory_cache[key]

            # Try L2 (Redis) cache
            if self.redis:
                try:
                    value = await self.redis.get(key)
                    if value:
                        deserialized = self._deserialize(value)
                        # Populate L1 cache
                        if use_memory_cache:
                            self.memory_cache[key] = deserialized
                        logger.debug(f"L2 cache hit: {key[:50]}")
                        return deserialized
                except Exception as e:
                    logger.error(f"Redis get error: {e}")

            logger.debug(f"Cache miss: {key[:50]}")
            return None

    async def set(
        self,
        key: str,
        value: Any,
        ttl: Optional[int] = None,
        use_memory_cache: bool = True,
    ) -> bool:
        """Set value in cache (L1 + L2)."""
        with ObservabilityContext("cache_set", {"key": key[:50]}):
            try:
                # Set in L1 (memory) cache
                if use_memory_cache:
                    self.memory_cache[key] = value

                # Set in L2 (Redis) cache
                if self.redis:
                    serialized = self._serialize(value)
                    if ttl:
                        await self.redis.setex(key, ttl, serialized)
                    else:
                        await self.redis.set(key, serialized)
                    logger.debug(f"Cached value: {key[:50]}")
                    return True

                return use_memory_cache
            except Exception as e:
                logger.error(f"Cache set error: {e}")
                return False

    async def delete(self, key: str) -> bool:
        """Delete key from cache."""
        with ObservabilityContext("cache_delete", {"key": key[:50]}):
            try:
                # Delete from L1
                self.memory_cache.pop(key, None)

                # Delete from L2
                if self.redis:
                    await self.redis.delete(key)
                
                logger.debug(f"Deleted from cache: {key[:50]}")
                return True
            except Exception as e:
                logger.error(f"Cache delete error: {e}")
                return False

    async def clear(self) -> bool:
        """Clear all caches."""
        try:
            # Clear L1
            self.memory_cache.clear()
            self.query_cache.clear()
            self.embedding_cache.clear()

            # Clear L2
            if self.redis:
                await self.redis.flushdb()
            
            logger.info("Cache cleared")
            return True
        except Exception as e:
            logger.error(f"Cache clear error: {e}")
            return False

    async def get_many(self, keys: list[str]) -> dict[str, Any]:
        """Get multiple values from cache."""
        with ObservabilityContext("cache_get_many", {"num_keys": len(keys)}):
            result = {}
            
            # Try L1 first
            missing_keys = []
            for key in keys:
                if key in self.memory_cache:
                    result[key] = self.memory_cache[key]
                else:
                    missing_keys.append(key)

            # Fetch missing from L2
            if missing_keys and self.redis:
                try:
                    values = await self.redis.mget(missing_keys)
                    for key, value in zip(missing_keys, values):
                        if value:
                            deserialized = self._deserialize(value)
                            result[key] = deserialized
                            # Populate L1
                            self.memory_cache[key] = deserialized
                except Exception as e:
                    logger.error(f"Redis mget error: {e}")

            return result

    async def set_many(
        self, mapping: dict[str, Any], ttl: Optional[int] = None
    ) -> bool:
        """Set multiple values in cache."""
        with ObservabilityContext("cache_set_many", {"num_keys": len(mapping)}):
            try:
                # Set in L1
                self.memory_cache.update(mapping)

                # Set in L2
                if self.redis:
                    pipe = self.redis.pipeline()
                    for key, value in mapping.items():
                        serialized = self._serialize(value)
                        if ttl:
                            pipe.setex(key, ttl, serialized)
                        else:
                            pipe.set(key, serialized)
                    await pipe.execute()
                
                return True
            except Exception as e:
                logger.error(f"Cache set_many error: {e}")
                return False

    def generate_query_key(self, query: str, filters: dict[str, Any]) -> str:
        """Generate cache key for query."""
        content = f"{query}:{json.dumps(filters, sort_keys=True)}"
        hash_value = hashlib.sha256(content.encode()).hexdigest()
        return f"query:{hash_value}"

    def generate_embedding_key(self, text: str, model: str, version: str) -> str:
        """Generate cache key for embedding."""
        content = f"{text}:{model}:{version}"
        hash_value = hashlib.sha256(content.encode()).hexdigest()
        return f"emb:{hash_value}"

    async def get_stats(self) -> dict[str, Any]:
        """Get cache statistics."""
        stats = {
            "l1_size": len(self.memory_cache),
            "l1_max_size": self.memory_cache.maxsize,
            "query_cache_size": len(self.query_cache),
            "embedding_cache_size": len(self.embedding_cache),
        }

        if self.redis:
            try:
                info = await self.redis.info("stats")
                stats.update(
                    {
                        "redis_hits": info.get("keyspace_hits", 0),
                        "redis_misses": info.get("keyspace_misses", 0),
                        "redis_connected": True,
                    }
                )
            except Exception as e:
                logger.error(f"Failed to get Redis stats: {e}")
                stats["redis_connected"] = False

        return stats


# Global cache manager instance
cache_manager = CacheManager()
