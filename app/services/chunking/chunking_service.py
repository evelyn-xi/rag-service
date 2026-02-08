"""Document chunking strategies."""

import re
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
from loguru import logger
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from app.core.observability import ObservabilityContext
from app.models.schemas import ChunkingStrategy


class BaseChunker(ABC):
    """Base class for chunking strategies."""

    @abstractmethod
    def chunk(self, text: str) -> list[str]:
        """Chunk text into smaller pieces."""
        pass


class FixedSizeChunker(BaseChunker):
    """Simple fixed-size chunking with overlap."""

    def __init__(self, chunk_size: int = 512, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str) -> list[str]:
        """Chunk text into fixed-size pieces."""
        with ObservabilityContext(
            "fixed_size_chunking",
            {"chunk_size": self.chunk_size, "overlap": self.overlap},
        ):
            words = text.split()
            chunks = []
            
            for i in range(0, len(words), self.chunk_size - self.overlap):
                chunk_words = words[i : i + self.chunk_size]
                chunk_text = " ".join(chunk_words)
                if chunk_text.strip():
                    chunks.append(chunk_text)
            
            logger.debug(f"Created {len(chunks)} chunks with fixed-size strategy")
            return chunks


class SlidingWindowChunker(BaseChunker):
    """Sliding window chunking with character-based sizing."""

    def __init__(self, chunk_size: int = 512, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str) -> list[str]:
        """Chunk text using sliding window."""
        with ObservabilityContext(
            "sliding_window_chunking",
            {"chunk_size": self.chunk_size, "overlap": self.overlap},
        ):
            chunks = []
            start = 0
            text_length = len(text)

            while start < text_length:
                end = start + self.chunk_size
                chunk = text[start:end]

                # Try to break at sentence boundary
                if end < text_length:
                    last_period = chunk.rfind(". ")
                    if last_period > self.chunk_size // 2:
                        chunk = chunk[: last_period + 1]
                        end = start + last_period + 1

                if chunk.strip():
                    chunks.append(chunk.strip())

                start = end - self.overlap

            logger.debug(f"Created {len(chunks)} chunks with sliding window strategy")
            return chunks


class RecursiveChunker(BaseChunker):
    """Recursive chunking that respects document structure."""

    def __init__(
        self,
        chunk_size: int = 1000,
        separators: Optional[list[str]] = None,
    ):
        self.chunk_size = chunk_size
        self.separators = separators or ["\n\n", "\n", ". ", " "]

    def chunk(self, text: str) -> list[str]:
        """Recursively chunk text using separators."""
        with ObservabilityContext(
            "recursive_chunking", {"chunk_size": self.chunk_size}
        ):
            chunks = self._recursive_split(text, self.separators)
            logger.debug(f"Created {len(chunks)} chunks with recursive strategy")
            return chunks

    def _recursive_split(self, text: str, separators: list[str]) -> list[str]:
        """Recursively split text."""
        if not separators:
            return [text] if len(text) <= self.chunk_size else self._split_by_chars(text)

        separator = separators[0]
        remaining_separators = separators[1:]

        splits = text.split(separator)
        chunks = []
        current_chunk = ""

        for split in splits:
            if len(current_chunk) + len(split) <= self.chunk_size:
                current_chunk += split + separator
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                
                if len(split) > self.chunk_size:
                    # Split further with next separator
                    chunks.extend(self._recursive_split(split, remaining_separators))
                    current_chunk = ""
                else:
                    current_chunk = split + separator

        if current_chunk:
            chunks.append(current_chunk.strip())

        return [c for c in chunks if c]

    def _split_by_chars(self, text: str) -> list[str]:
        """Split text by characters as last resort."""
        return [
            text[i : i + self.chunk_size]
            for i in range(0, len(text), self.chunk_size)
        ]


class SemanticChunker(BaseChunker):
    """Semantic chunking using sentence embeddings."""

    def __init__(
        self,
        model: str = "sentence-transformers/all-MiniLM-L6-v2",
        threshold: float = 0.5,
        min_chunk_size: int = 100,
        max_chunk_size: int = 1000,
    ):
        self.model = SentenceTransformer(model)
        self.threshold = threshold
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size

    def chunk(self, text: str) -> list[str]:
        """Chunk text based on semantic similarity."""
        with ObservabilityContext(
            "semantic_chunking", {"threshold": self.threshold}
        ) as ctx:
            # Split into sentences
            sentences = self._split_sentences(text)
            
            if len(sentences) <= 1:
                return [text]

            # Generate embeddings for sentences
            embeddings = self.model.encode(sentences)
            
            # Calculate similarity matrix
            similarities = cosine_similarity(embeddings[:-1], embeddings[1:])
            
            # Find split points where similarity drops below threshold
            split_indices = [0]
            current_chunk_size = len(sentences[0])
            
            for i in range(len(similarities)):
                current_chunk_size += len(sentences[i + 1])
                
                # Split if similarity is low or chunk is too large
                if (
                    similarities[i][i] < self.threshold
                    and current_chunk_size >= self.min_chunk_size
                ) or current_chunk_size >= self.max_chunk_size:
                    split_indices.append(i + 1)
                    current_chunk_size = 0
            
            split_indices.append(len(sentences))
            
            # Create chunks
            chunks = []
            for i in range(len(split_indices) - 1):
                chunk_sentences = sentences[split_indices[i] : split_indices[i + 1]]
                chunk = " ".join(chunk_sentences)
                if chunk.strip():
                    chunks.append(chunk.strip())
            
            ctx.add_event("semantic_chunking_complete", {"num_chunks": len(chunks)})
            logger.debug(f"Created {len(chunks)} chunks with semantic strategy")
            return chunks

    def _split_sentences(self, text: str) -> list[str]:
        """Split text into sentences."""
        # Simple sentence splitting (can be improved with spaCy)
        sentences = re.split(r"(?<=[.!?])\s+", text)
        return [s.strip() for s in sentences if s.strip()]


class ChunkingService:
    """Service for document chunking."""

    def __init__(self):
        self._chunkers: dict[str, BaseChunker] = {}

    def get_chunker(
        self,
        strategy: ChunkingStrategy,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        **kwargs,
    ) -> BaseChunker:
        """Get chunker instance."""
        cache_key = f"{strategy}:{chunk_size}:{chunk_overlap}"
        
        if cache_key not in self._chunkers:
            if strategy == ChunkingStrategy.FIXED_SIZE:
                chunker = FixedSizeChunker(chunk_size, chunk_overlap)
            elif strategy == ChunkingStrategy.SLIDING_WINDOW:
                chunker = SlidingWindowChunker(chunk_size, chunk_overlap)
            elif strategy == ChunkingStrategy.RECURSIVE:
                chunker = RecursiveChunker(chunk_size)
            elif strategy == ChunkingStrategy.SEMANTIC:
                chunker = SemanticChunker(
                    threshold=kwargs.get("threshold", 0.5),
                    max_chunk_size=chunk_size,
                )
            else:
                raise ValueError(f"Unknown chunking strategy: {strategy}")
            
            self._chunkers[cache_key] = chunker
        
        return self._chunkers[cache_key]

    def chunk_document(
        self,
        text: str,
        strategy: ChunkingStrategy = ChunkingStrategy.SEMANTIC,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        **kwargs,
    ) -> list[str]:
        """Chunk document using specified strategy."""
        with ObservabilityContext(
            "chunk_document",
            {
                "strategy": strategy.value,
                "chunk_size": chunk_size,
                "text_length": len(text),
            },
        ):
            chunker = self.get_chunker(strategy, chunk_size, chunk_overlap, **kwargs)
            chunks = chunker.chunk(text)
            
            logger.info(
                f"Chunked document into {len(chunks)} chunks using {strategy.value}"
            )
            return chunks
