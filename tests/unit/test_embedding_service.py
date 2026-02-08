"""Unit tests for embedding service."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.services.embedding.embedding_service import EmbeddingService
from app.services.cache.cache_manager import CacheManager


@pytest.fixture
def cache_manager():
    """Mock cache manager."""
    manager = MagicMock(spec=CacheManager)
    manager.get = AsyncMock(return_value=None)
    manager.set = AsyncMock(return_value=True)
    return manager


@pytest.fixture
def embedding_service(cache_manager):
    """Create embedding service with mocked cache."""
    return EmbeddingService(cache_manager=cache_manager)


class TestEmbeddingService:
    """Test cases for EmbeddingService."""

    @pytest.mark.asyncio
    async def test_generate_embedding_openai(self, embedding_service):
        """Test OpenAI embedding generation."""
        # Mock OpenAI client
        mock_response = MagicMock()
        mock_response.data = [MagicMock(embedding=[0.1, 0.2, 0.3])]
        
        with patch.object(
            embedding_service.openai_client.embeddings,
            'create',
            new=AsyncMock(return_value=mock_response)
        ):
            result = await embedding_service.generate_embedding_openai(
                text="test text",
                model="text-embedding-3-small"
            )
            
            assert result == [0.1, 0.2, 0.3]
            assert len(result) == 3

    @pytest.mark.asyncio
    async def test_embedding_cache_hit(self, embedding_service, cache_manager):
        """Test embedding cache hit."""
        # Setup cache to return cached embedding
        cache_manager.get = AsyncMock(return_value=[0.5, 0.6, 0.7])
        
        result = await embedding_service.get_cached_embedding(
            text="cached text",
            model="text-embedding-3-small"
        )
        
        assert result == [0.5, 0.6, 0.7]
        cache_manager.get.assert_called_once()

    @pytest.mark.asyncio
    async def test_embedding_cache_miss(self, embedding_service, cache_manager):
        """Test embedding cache miss."""
        cache_manager.get = AsyncMock(return_value=None)
        
        result = await embedding_service.get_cached_embedding(
            text="uncached text",
            model="text-embedding-3-small"
        )
        
        assert result is None
        cache_manager.get.assert_called_once()

    @pytest.mark.asyncio
    async def test_batch_embedding_generation(self, embedding_service):
        """Test batch embedding generation."""
        texts = ["text 1", "text 2", "text 3"]
        
        # Mock OpenAI batch response
        mock_response = MagicMock()
        mock_response.data = [
            MagicMock(embedding=[0.1, 0.2]),
            MagicMock(embedding=[0.3, 0.4]),
            MagicMock(embedding=[0.5, 0.6]),
        ]
        
        with patch.object(
            embedding_service.openai_client.embeddings,
            'create',
            new=AsyncMock(return_value=mock_response)
        ):
            results = await embedding_service.generate_embeddings_batch(
                texts=texts,
                model="text-embedding-3-small"
            )
            
            assert len(results) == 3
            assert results[0] == [0.1, 0.2]
            assert results[1] == [0.3, 0.4]
            assert results[2] == [0.5, 0.6]

    def test_get_embedding_dimension(self, embedding_service):
        """Test getting embedding dimensions for different models."""
        assert embedding_service.get_embedding_dimension("text-embedding-3-small") == 1536
        assert embedding_service.get_embedding_dimension("text-embedding-3-large") == 3072
        assert embedding_service.get_embedding_dimension("unknown-model") == 1536

    def test_get_embedding_version(self, embedding_service):
        """Test getting embedding version."""
        version = embedding_service._get_embedding_version("text-embedding-3-small")
        assert isinstance(version, str)
        assert len(version) > 0


@pytest.mark.asyncio
async def test_embedding_service_initialization():
    """Test embedding service initialization."""
    service = EmbeddingService()
    assert service.openai_client is not None
    assert service.anthropic_client is not None
    assert service._sentence_transformers == {}
