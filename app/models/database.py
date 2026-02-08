"""Database models and schemas."""

import uuid
from datetime import datetime
from typing import Any, Optional

from sqlalchemy import JSON, Column, DateTime, Float, Integer, String, Text, Index
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from app.core.config import settings

# Create async engine
engine = create_async_engine(
    str(settings.database_url),
    pool_size=settings.db_pool_size,
    max_overflow=settings.db_max_overflow,
    pool_timeout=settings.db_pool_timeout,
    echo=settings.db_echo,
)

# Create async session factory
AsyncSessionLocal = sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)

# Base class for models
Base = declarative_base()


class Document(Base):
    """Document metadata model."""

    __tablename__ = "documents"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    tenant_id = Column(String(255), nullable=False, index=True)
    document_id = Column(String(255), nullable=False)
    title = Column(String(500))
    content_hash = Column(String(64), nullable=False)
    metadata = Column(JSON, default={})
    source = Column(String(255))
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Indexing
    __table_args__ = (
        Index("idx_tenant_document", "tenant_id", "document_id", unique=True),
        Index("idx_created_at", "created_at"),
    )


class DocumentChunk(Base):
    """Document chunk with embedding version tracking."""

    __tablename__ = "document_chunks"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_id = Column(UUID(as_uuid=True), nullable=False, index=True)
    tenant_id = Column(String(255), nullable=False, index=True)
    chunk_index = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    
    # Chunking metadata
    chunking_strategy = Column(String(50), nullable=False)
    chunk_size = Column(Integer)
    chunk_overlap = Column(Integer)
    
    # Embedding metadata
    embedding_model = Column(String(100), nullable=False)
    embedding_version = Column(String(50), nullable=False)
    embedding_dimension = Column(Integer, nullable=False)
    
    # Vector store reference
    vector_id = Column(String(255), nullable=False, unique=True)
    
    # Metadata
    metadata = Column(JSON, default={})
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    
    __table_args__ = (
        Index("idx_document_chunk", "document_id", "chunk_index"),
        Index("idx_tenant_vector", "tenant_id", "vector_id"),
        Index("idx_embedding_version", "embedding_model", "embedding_version"),
    )


class QueryLog(Base):
    """Query logging for analytics."""

    __tablename__ = "query_logs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    tenant_id = Column(String(255), nullable=False, index=True)
    query_text = Column(Text, nullable=False)
    query_hash = Column(String(64), nullable=False, index=True)
    
    # Retrieval metadata
    top_k = Column(Integer)
    search_type = Column(String(50))
    filters = Column(JSON)
    
    # Results
    num_results = Column(Integer)
    avg_score = Column(Float)
    
    # Performance
    retrieval_duration_ms = Column(Float)
    generation_duration_ms = Column(Float)
    total_duration_ms = Column(Float)
    
    # Cache
    cache_hit = Column(String(50))
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    
    __table_args__ = (
        Index("idx_tenant_created", "tenant_id", "created_at"),
        Index("idx_query_hash", "query_hash"),
    )


class EmbeddingVersion(Base):
    """Track embedding model versions."""

    __tablename__ = "embedding_versions"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_name = Column(String(100), nullable=False)
    version = Column(String(50), nullable=False)
    dimension = Column(Integer, nullable=False)
    
    # Provider info
    provider = Column(String(50))
    api_endpoint = Column(String(255))
    
    # Configuration
    config = Column(JSON, default={})
    
    # Status
    is_active = Column(String(10), default="active")
    deprecated_at = Column(DateTime)
    
    # Metadata
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    __table_args__ = (
        Index("idx_model_version", "model_name", "version", unique=True),
        Index("idx_active", "is_active"),
    )


async def get_db() -> AsyncSession:
    """Get database session."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


async def init_db() -> None:
    """Initialize database tables."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
