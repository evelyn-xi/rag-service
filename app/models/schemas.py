"""Pydantic schemas for request/response validation."""

from datetime import datetime
from enum import Enum
from typing import Any, Optional
from uuid import UUID

from pydantic import BaseModel, Field, field_validator


class ChunkingStrategy(str, Enum):
    """Supported chunking strategies."""

    SEMANTIC = "semantic"
    SLIDING_WINDOW = "sliding_window"
    RECURSIVE = "recursive"
    FIXED_SIZE = "fixed_size"


class SearchType(str, Enum):
    """Supported search types."""

    DENSE = "dense"
    SPARSE = "sparse"
    HYBRID = "hybrid"


class EmbeddingModel(str, Enum):
    """Supported embedding models."""

    OPENAI_SMALL = "text-embedding-3-small"
    OPENAI_LARGE = "text-embedding-3-large"
    OPENAI_ADA = "text-embedding-ada-002"
    SENTENCE_TRANSFORMER = "sentence-transformers/all-MiniLM-L6-v2"


# Request Schemas


class ChunkingConfig(BaseModel):
    """Chunking configuration."""

    strategy: ChunkingStrategy = ChunkingStrategy.SEMANTIC
    chunk_size: int = Field(default=512, ge=100, le=2048)
    chunk_overlap: int = Field(default=50, ge=0, le=500)
    separators: Optional[list[str]] = None


class EmbeddingConfig(BaseModel):
    """Embedding configuration."""

    model: str = "text-embedding-3-small"
    dimension: Optional[int] = None
    normalize: bool = True


class DocumentIngestRequest(BaseModel):
    """Document ingestion request."""

    document_id: str = Field(..., min_length=1, max_length=255)
    content: str = Field(..., min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)
    title: Optional[str] = Field(None, max_length=500)
    source: Optional[str] = Field(None, max_length=255)
    chunking_config: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embedding_config: EmbeddingConfig = Field(default_factory=EmbeddingConfig)


class SearchFilters(BaseModel):
    """Search filters."""

    source: Optional[str] = None
    date_from: Optional[datetime] = None
    date_to: Optional[datetime] = None
    metadata: Optional[dict[str, Any]] = None


class SearchRequest(BaseModel):
    """Search request."""

    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=50)
    search_type: SearchType = SearchType.HYBRID
    filters: Optional[SearchFilters] = None
    threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    use_reranking: bool = True


class GenerationConfig(BaseModel):
    """LLM generation configuration."""

    model: str = "claude-sonnet-4-5-20250929"
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1000, ge=1, le=4096)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    system_prompt: Optional[str] = None


class QueryRequest(BaseModel):
    """RAG query request."""

    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=50)
    search_type: SearchType = SearchType.HYBRID
    filters: Optional[SearchFilters] = None
    use_reranking: bool = True
    generation_config: GenerationConfig = Field(default_factory=GenerationConfig)
    stream: bool = False


# Response Schemas


class ChunkMetadata(BaseModel):
    """Chunk metadata."""

    chunk_id: UUID
    document_id: UUID
    chunk_index: int
    score: float
    content: str
    metadata: dict[str, Any]


class SearchResult(BaseModel):
    """Search result."""

    chunk_id: UUID
    document_id: UUID
    score: float
    content: str
    metadata: dict[str, Any]


class SearchResponse(BaseModel):
    """Search response."""

    results: list[SearchResult]
    total: int
    query: str
    search_type: str
    duration_ms: float
    cache_hit: bool = False


class QueryResponse(BaseModel):
    """RAG query response."""

    answer: str
    sources: list[ChunkMetadata]
    query: str
    model: str
    retrieval_duration_ms: float
    generation_duration_ms: float
    total_duration_ms: float
    cache_hit: bool = False


class DocumentIngestResponse(BaseModel):
    """Document ingestion response."""

    document_id: UUID
    num_chunks: int
    embedding_model: str
    embedding_version: str
    chunking_strategy: str
    processing_duration_ms: float


class DocumentInfo(BaseModel):
    """Document information."""

    id: UUID
    document_id: str
    title: Optional[str]
    source: Optional[str]
    metadata: dict[str, Any]
    created_at: datetime
    updated_at: datetime


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    version: str
    timestamp: datetime
    checks: dict[str, str]


class MetricsResponse(BaseModel):
    """Metrics response."""

    total_documents: int
    total_chunks: int
    cache_hit_rate: float
    avg_query_duration_ms: float
    queries_per_minute: float


# Internal Schemas


class CachedEmbedding(BaseModel):
    """Cached embedding."""

    embedding: list[float]
    model: str
    version: str
    timestamp: datetime


class CachedQuery(BaseModel):
    """Cached query result."""

    results: list[SearchResult]
    timestamp: datetime
    ttl: int


class EmbeddingBatch(BaseModel):
    """Batch of texts for embedding."""

    texts: list[str]
    model: str
    batch_id: str


class VectorSearchParams(BaseModel):
    """Vector search parameters."""

    query_vector: list[float]
    top_k: int
    threshold: float
    filters: Optional[dict[str, Any]] = None


# Error Schemas


class ErrorDetail(BaseModel):
    """Error detail."""

    code: str
    message: str
    details: Optional[dict[str, Any]] = None


class ErrorResponse(BaseModel):
    """Error response."""

    error: ErrorDetail
    request_id: str
    timestamp: datetime
