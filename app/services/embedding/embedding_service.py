"""Embedding generation service with versioning and caching."""

import hashlib
import time
from typing import Any, Optional

import openai
from anthropic import Anthropic
from loguru import logger
from sentence_transformers import SentenceTransformer
from tenacity import retry, stop_after_attempt, wait_exponential

from app.core.config import settings
from app.core.observability import ObservabilityContext, prom_metrics
from app.services.cache.cache_manager import CacheManager


class EmbeddingService:
    """Service for generating and managing embeddings."""

    def __init__(self, cache_manager: Optional[CacheManager] = None):
        self.cache_manager = cache_manager
        self.openai_client = openai.AsyncOpenAI(api_key=settings.openai_api_key)
        self.anthropic_client = Anthropic(api_key=settings.anthropic_api_key)
        self._sentence_transformers: dict[str, SentenceTransformer] = {}

    def _get_embedding_version(self, model: str) -> str:
        """Get version for embedding model."""
        # In production, this would query the database
        versions = {
            "text-embedding-3-small": "v3.0",
            "text-embedding-3-large": "v3.0",
            "text-embedding-ada-002": "v2.0",
            "sentence-transformers/all-MiniLM-L6-v2": "v1.0",
        }
        return versions.get(model, "v1.0")

    def _get_cache_key(self, text: str, model: str) -> str:
        """Generate cache key for embedding."""
        version = self._get_embedding_version(model)
        content = f"{text}:{model}:{version}"
        return f"emb:{hashlib.sha256(content.encode()).hexdigest()}"

    async def get_cached_embedding(
        self, text: str, model: str
    ) -> Optional[list[float]]:
        """Get cached embedding if available."""
        if not self.cache_manager:
            return None

        cache_key = self._get_cache_key(text, model)
        cached = await self.cache_manager.get(cache_key)

        if cached:
            prom_metrics.cache_hits.labels(cache_type="embedding").inc()
            logger.debug(f"Embedding cache hit for model {model}")
            return cached.get("embedding")

        prom_metrics.cache_misses.labels(cache_type="embedding").inc()
        return None

    async def cache_embedding(
        self, text: str, model: str, embedding: list[float]
    ) -> None:
        """Cache embedding."""
        if not self.cache_manager:
            return

        cache_key = self._get_cache_key(text, model)
        await self.cache_manager.set(
            cache_key,
            {
                "embedding": embedding,
                "model": model,
                "version": self._get_embedding_version(model),
            },
            ttl=settings.embedding_cache_ttl,
        )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
    )
    async def generate_embedding_openai(
        self, text: str, model: str = "text-embedding-3-small"
    ) -> list[float]:
        """Generate embedding using OpenAI."""
        with ObservabilityContext(
            "generate_embedding_openai", {"model": model}
        ) as ctx:
            start_time = time.time()

            # Check cache
            cached = await self.get_cached_embedding(text, model)
            if cached:
                return cached

            # Generate embedding
            response = await self.openai_client.embeddings.create(
                input=text, model=model
            )

            embedding = response.data[0].embedding
            duration = time.time() - start_time

            # Cache result
            await self.cache_embedding(text, model, embedding)

            # Metrics
            prom_metrics.embedding_generation_duration.labels(model=model).observe(
                duration
            )
            prom_metrics.embeddings_generated.labels(model=model).inc()

            ctx.add_event("embedding_generated", {"duration": duration})

            return embedding

    def _get_sentence_transformer(self, model: str) -> SentenceTransformer:
        """Get or load sentence transformer model."""
        if model not in self._sentence_transformers:
            self._sentence_transformers[model] = SentenceTransformer(model)
        return self._sentence_transformers[model]

    async def generate_embedding_sentence_transformer(
        self, text: str, model: str = "sentence-transformers/all-MiniLM-L6-v2"
    ) -> list[float]:
        """Generate embedding using sentence transformers."""
        with ObservabilityContext(
            "generate_embedding_sentence_transformer", {"model": model}
        ):
            start_time = time.time()

            # Check cache
            cached = await self.get_cached_embedding(text, model)
            if cached:
                return cached

            # Generate embedding
            transformer = self._get_sentence_transformer(model)
            embedding = transformer.encode(text, convert_to_tensor=False).tolist()

            duration = time.time() - start_time

            # Cache result
            await self.cache_embedding(text, model, embedding)

            # Metrics
            prom_metrics.embedding_generation_duration.labels(model=model).observe(
                duration
            )
            prom_metrics.embeddings_generated.labels(model=model).inc()

            return embedding

    async def generate_embeddings_batch(
        self, texts: list[str], model: str = "text-embedding-3-small"
    ) -> list[list[float]]:
        """Generate embeddings for batch of texts."""
        with ObservabilityContext(
            "generate_embeddings_batch",
            {"model": model, "batch_size": len(texts)},
        ) as ctx:
            embeddings = []
            uncached_texts = []
            uncached_indices = []

            # Check cache for each text
            for idx, text in enumerate(texts):
                cached = await self.get_cached_embedding(text, model)
                if cached:
                    embeddings.append((idx, cached))
                else:
                    uncached_texts.append(text)
                    uncached_indices.append(idx)

            ctx.add_event(
                "cache_check_complete",
                {
                    "cached": len(embeddings),
                    "uncached": len(uncached_texts),
                },
            )

            # Generate embeddings for uncached texts
            if uncached_texts:
                if model.startswith("text-embedding"):
                    # OpenAI batch embedding
                    response = await self.openai_client.embeddings.create(
                        input=uncached_texts, model=model
                    )
                    new_embeddings = [item.embedding for item in response.data]
                else:
                    # Sentence transformer batch
                    transformer = self._get_sentence_transformer(model)
                    new_embeddings = transformer.encode(
                        uncached_texts, convert_to_tensor=False
                    ).tolist()

                # Cache new embeddings
                for text, embedding in zip(uncached_texts, new_embeddings):
                    await self.cache_embedding(text, model, embedding)
                    prom_metrics.embeddings_generated.labels(model=model).inc()

                # Combine with cached embeddings
                for idx, embedding in zip(uncached_indices, new_embeddings):
                    embeddings.append((idx, embedding))

            # Sort by original index
            embeddings.sort(key=lambda x: x[0])
            return [emb for _, emb in embeddings]

    async def generate_embedding(
        self, text: str, model: str = "text-embedding-3-small"
    ) -> list[float]:
        """Generate embedding using specified model."""
        if model.startswith("text-embedding"):
            return await self.generate_embedding_openai(text, model)
        elif model.startswith("sentence-transformers"):
            return await self.generate_embedding_sentence_transformer(text, model)
        else:
            raise ValueError(f"Unsupported embedding model: {model}")

    def get_embedding_dimension(self, model: str) -> int:
        """Get embedding dimension for model."""
        dimensions = {
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072,
            "text-embedding-ada-002": 1536,
            "sentence-transformers/all-MiniLM-L6-v2": 384,
        }
        return dimensions.get(model, 1536)
