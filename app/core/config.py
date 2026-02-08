"""Core configuration management for RAG service."""

from functools import lru_cache
from typing import Any, Optional

from pydantic import Field, PostgresDsn, RedisDsn, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with validation."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # API Configuration
    api_title: str = "Enterprise RAG Service"
    api_version: str = "1.0.0"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_workers: int = 4
    debug: bool = False

    # Database
    database_url: PostgresDsn
    db_pool_size: int = 20
    db_max_overflow: int = 40
    db_pool_timeout: int = 30
    db_echo: bool = False

    # Redis
    redis_url: RedisDsn
    redis_max_connections: int = 50
    redis_socket_timeout: int = 5
    redis_socket_connect_timeout: int = 5

    # Qdrant Vector Store
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_grpc_port: int = 6334
    qdrant_api_key: Optional[str] = None
    qdrant_prefer_grpc: bool = True
    qdrant_timeout: int = 30

    # LLM Provider API Keys
    openai_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    cohere_api_key: Optional[str] = None

    # Embedding Configuration
    default_embedding_model: str = "text-embedding-3-small"
    embedding_dimension: int = 1536
    embedding_batch_size: int = 100
    max_embedding_tokens: int = 8191

    # Chunking Configuration
    default_chunk_size: int = 512
    default_chunk_overlap: int = 50
    max_chunk_size: int = 2048
    min_chunk_size: int = 100

    # Retrieval Configuration
    default_top_k: int = 5
    max_top_k: int = 50
    similarity_threshold: float = 0.7
    enable_reranking: bool = True
    reranking_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Generation Configuration
    default_llm_model: str = "claude-sonnet-4-5-20250929"
    default_temperature: float = 0.7
    default_max_tokens: int = 1000
    max_max_tokens: int = 4096

    # Cache Configuration
    enable_cache: bool = True
    cache_ttl_seconds: int = 3600
    cache_max_size: int = 10000
    embedding_cache_ttl: int = 86400  # 24 hours
    query_cache_ttl: int = 1800  # 30 minutes

    # Rate Limiting
    rate_limit_enabled: bool = True
    rate_limit_requests_per_minute: int = 60
    rate_limit_burst_size: int = 100

    # Observability
    enable_metrics: bool = True
    metrics_port: int = 9090
    enable_tracing: bool = True
    otel_exporter_otlp_endpoint: str = "http://localhost:4317"
    service_name: str = "enterprise-rag-service"
    log_level: str = "INFO"
    structured_logging: bool = True

    # Security
    secret_key: str = Field(..., min_length=32)
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    cors_origins: list[str] = ["*"]
    cors_allow_credentials: bool = True
    cors_allow_methods: list[str] = ["*"]
    cors_allow_headers: list[str] = ["*"]

    # Performance
    max_concurrent_requests: int = 100
    request_timeout_seconds: int = 60
    shutdown_timeout_seconds: int = 10

    # Feature Flags
    enable_hybrid_search: bool = True
    enable_semantic_cache: bool = True
    enable_query_expansion: bool = False
    enable_auto_chunking: bool = True

    @field_validator("database_url", mode="before")
    @classmethod
    def validate_database_url(cls, v: Any) -> Any:
        """Ensure database URL uses asyncpg driver."""
        if isinstance(v, str) and v.startswith("postgresql://"):
            return v.replace("postgresql://", "postgresql+asyncpg://")
        return v

    @property
    def qdrant_url(self) -> str:
        """Construct Qdrant URL."""
        protocol = "grpc" if self.qdrant_prefer_grpc else "http"
        port = self.qdrant_grpc_port if self.qdrant_prefer_grpc else self.qdrant_port
        return f"{protocol}://{self.qdrant_host}:{port}"

    @property
    def cors_config(self) -> dict[str, Any]:
        """CORS configuration dictionary."""
        return {
            "allow_origins": self.cors_origins,
            "allow_credentials": self.cors_allow_credentials,
            "allow_methods": self.cors_allow_methods,
            "allow_headers": self.cors_allow_headers,
        }


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


# Export settings instance
settings = get_settings()
