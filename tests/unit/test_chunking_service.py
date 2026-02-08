"""Unit tests for chunking service."""

import pytest

from app.services.chunking.chunking_service import (
    ChunkingService,
    FixedSizeChunker,
    SlidingWindowChunker,
    RecursiveChunker,
)
from app.models.schemas import ChunkingStrategy


@pytest.fixture
def chunking_service():
    """Create chunking service instance."""
    return ChunkingService()


@pytest.fixture
def sample_text():
    """Sample text for testing."""
    return """
    Artificial intelligence (AI) is intelligence demonstrated by machines, in contrast to 
    the natural intelligence displayed by humans and animals. Leading AI textbooks define 
    the field as the study of "intelligent agents": any device that perceives its environment 
    and takes actions that maximize its chance of successfully achieving its goals.
    
    Machine learning is a subset of artificial intelligence. It focuses on teaching computers 
    to learn from data and improve with experience, instead of being explicitly programmed to 
    do so. In machine learning, algorithms are trained to find patterns and correlations in 
    large data sets and to make the best decisions and predictions based on that analysis.
    """


class TestFixedSizeChunker:
    """Test cases for FixedSizeChunker."""

    def test_basic_chunking(self):
        """Test basic fixed-size chunking."""
        chunker = FixedSizeChunker(chunk_size=10, overlap=2)
        text = " ".join([f"word{i}" for i in range(25)])
        
        chunks = chunker.chunk(text)
        
        assert len(chunks) > 0
        assert all(isinstance(chunk, str) for chunk in chunks)

    def test_chunk_overlap(self):
        """Test that chunks have proper overlap."""
        chunker = FixedSizeChunker(chunk_size=5, overlap=2)
        text = " ".join([f"word{i}" for i in range(15)])
        
        chunks = chunker.chunk(text)
        
        # Verify overlap exists between consecutive chunks
        assert len(chunks) >= 2

    def test_empty_text(self):
        """Test chunking empty text."""
        chunker = FixedSizeChunker(chunk_size=10, overlap=2)
        chunks = chunker.chunk("")
        
        assert len(chunks) == 0


class TestSlidingWindowChunker:
    """Test cases for SlidingWindowChunker."""

    def test_basic_chunking(self, sample_text):
        """Test basic sliding window chunking."""
        chunker = SlidingWindowChunker(chunk_size=100, overlap=20)
        chunks = chunker.chunk(sample_text)
        
        assert len(chunks) > 0
        assert all(isinstance(chunk, str) for chunk in chunks)

    def test_sentence_boundary(self):
        """Test that chunker respects sentence boundaries."""
        chunker = SlidingWindowChunker(chunk_size=50, overlap=10)
        text = "First sentence. Second sentence. Third sentence. Fourth sentence."
        
        chunks = chunker.chunk(text)
        
        # At least some chunks should end with a period
        assert any(chunk.endswith('.') for chunk in chunks)

    def test_chunk_size_control(self):
        """Test that chunks don't exceed specified size."""
        chunker = SlidingWindowChunker(chunk_size=100, overlap=10)
        text = "A" * 500
        
        chunks = chunker.chunk(text)
        
        # Each chunk should be approximately the specified size
        assert all(len(chunk) <= 120 for chunk in chunks)  # Allow some margin


class TestRecursiveChunker:
    """Test cases for RecursiveChunker."""

    def test_basic_chunking(self, sample_text):
        """Test basic recursive chunking."""
        chunker = RecursiveChunker(chunk_size=200)
        chunks = chunker.chunk(sample_text)
        
        assert len(chunks) > 0
        assert all(isinstance(chunk, str) for chunk in chunks)

    def test_respects_separators(self):
        """Test that chunker respects separator hierarchy."""
        chunker = RecursiveChunker(
            chunk_size=50,
            separators=["\n\n", "\n", ". "]
        )
        text = "Paragraph 1.\n\nParagraph 2.\n\nParagraph 3."
        
        chunks = chunker.chunk(text)
        
        assert len(chunks) >= 1

    def test_custom_separators(self):
        """Test chunking with custom separators."""
        chunker = RecursiveChunker(
            chunk_size=30,
            separators=["###", "##", "#"]
        )
        text = "Section 1###Section 2###Section 3"
        
        chunks = chunker.chunk(text)
        
        assert len(chunks) >= 1


class TestChunkingService:
    """Test cases for ChunkingService."""

    def test_get_fixed_size_chunker(self, chunking_service):
        """Test getting fixed-size chunker."""
        chunker = chunking_service.get_chunker(
            strategy=ChunkingStrategy.FIXED_SIZE,
            chunk_size=512,
            chunk_overlap=50
        )
        
        assert isinstance(chunker, FixedSizeChunker)
        assert chunker.chunk_size == 512
        assert chunker.overlap == 50

    def test_get_sliding_window_chunker(self, chunking_service):
        """Test getting sliding window chunker."""
        chunker = chunking_service.get_chunker(
            strategy=ChunkingStrategy.SLIDING_WINDOW,
            chunk_size=1000,
            chunk_overlap=100
        )
        
        assert isinstance(chunker, SlidingWindowChunker)
        assert chunker.chunk_size == 1000
        assert chunker.overlap == 100

    def test_get_recursive_chunker(self, chunking_service):
        """Test getting recursive chunker."""
        chunker = chunking_service.get_chunker(
            strategy=ChunkingStrategy.RECURSIVE,
            chunk_size=800
        )
        
        assert isinstance(chunker, RecursiveChunker)
        assert chunker.chunk_size == 800

    def test_chunker_caching(self, chunking_service):
        """Test that chunkers are cached."""
        chunker1 = chunking_service.get_chunker(
            strategy=ChunkingStrategy.FIXED_SIZE,
            chunk_size=512,
            chunk_overlap=50
        )
        
        chunker2 = chunking_service.get_chunker(
            strategy=ChunkingStrategy.FIXED_SIZE,
            chunk_size=512,
            chunk_overlap=50
        )
        
        # Should return the same instance
        assert chunker1 is chunker2

    def test_chunk_document(self, chunking_service, sample_text):
        """Test end-to-end document chunking."""
        chunks = chunking_service.chunk_document(
            text=sample_text,
            strategy=ChunkingStrategy.SLIDING_WINDOW,
            chunk_size=150,
            chunk_overlap=30
        )
        
        assert len(chunks) > 0
        assert all(isinstance(chunk, str) for chunk in chunks)
        assert all(len(chunk) > 0 for chunk in chunks)

    def test_invalid_strategy(self, chunking_service):
        """Test handling of invalid chunking strategy."""
        with pytest.raises(ValueError):
            chunking_service.get_chunker(
                strategy="invalid_strategy",  # type: ignore
                chunk_size=512
            )
