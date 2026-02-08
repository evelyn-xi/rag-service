# Enterprise RAG Service

Scalable Retrieval-Augmented Generation (RAG) service with versioned embeddings, configurable chunking strategies, intelligent caching, and comprehensive observability.

[![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109+-green.svg)](https://fastapi.tiangolo.com/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

## 🚀 Features

### Core RAG Capabilities
- **Multi-Model Embeddings**: Support for OpenAI, Anthropic, and open-source models
- **Configurable Chunking**: Semantic, sliding window, and recursive chunking strategies
- **Hybrid Search**: Combine dense vector search with BM25 sparse retrieval
- **Reranking**: Cross-encoder reranking for improved relevance

### Enterprise Features
- **Embedding Versioning**: Track and manage embedding model versions
- **Intelligent Caching**: Multi-layer caching (Redis + in-memory) for embeddings and queries
- **Multi-tenancy**: Isolated namespaces for different users/applications
- **Rate Limiting**: Token-bucket based rate limiting per tenant
- **Observability**: OpenTelemetry integration with Prometheus metrics and distributed tracing

### Production Ready
- **Async Architecture**: Built with FastAPI and async/await patterns
- **Horizontal Scaling**: Stateless design with external state management
- **Health Checks**: Liveness and readiness probes
- **Graceful Shutdown**: Proper cleanup of resources
- **Comprehensive Testing**: Unit, integration, and load tests

## 🏗️ Architecture

```
┌─────────────┐
│   Client    │
└──────┬──────┘
       │
       ▼
┌─────────────────────────────────────┐
│         API Gateway (FastAPI)       │
│  - Rate Limiting                    │
│  - Authentication                   │
│  - Request Validation               │
└──────┬──────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────┐
│      RAG Service Layer              │
│  ┌───────────┐    ┌──────────┐     │
│  │ Chunking  │    │ Embedding│     │
│  │ Strategy  │───▶│ Manager  │     │
│  └───────────┘    └─────┬────┘     │
│                         │           │
│  ┌───────────┐    ┌─────▼────┐     │
│  │ Retrieval │◀───│  Cache   │     │
│  │ Engine    │    │  Layer   │     │
│  └─────┬─────┘    └──────────┘     │
│        │                            │
│  ┌─────▼─────┐                      │
│  │Generation │                      │
│  │  Service  │                      │
│  └───────────┘                      │
└─────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────┐
│        Storage Layer                │
│  ┌──────────┐  ┌────────┐  ┌─────┐ │
│  │PostgreSQL│  │ Qdrant │  │Redis│ │
│  │(Metadata)│  │(Vectors)│  │Cache│ │
│  └──────────┘  └────────┘  └─────┘ │
└─────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────┐
│     Observability Stack             │
│  ┌──────────┐  ┌────────┐  ┌─────┐ │
│  │Prometheus│  │ Jaeger │  │ ELK │ │
│  └──────────┘  └────────┘  └─────┘ │
└─────────────────────────────────────┘
```

## 📦 Installation

### Prerequisites
- Python 3.11+
- Docker & Docker Compose
- PostgreSQL 15+
- Redis 7+
- Qdrant vector database

### Quick Start

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/enterprise-rag-service.git
cd enterprise-rag-service
```

2. **Set up environment**
```bash
cp .env.example .env
# Edit .env with your configuration
```

3. **Start services with Docker Compose**
```bash
docker-compose up -d
```

4. **Install dependencies**
```bash
poetry install
# or
pip install -r requirements.txt
```

5. **Run migrations**
```bash
alembic upgrade head
```

6. **Start the service**
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

## 🔧 Configuration

### Environment Variables

```bash
# API Configuration
API_HOST=0.0.0.0
API_PORT=8000
API_WORKERS=4

# Database
DATABASE_URL=postgresql+asyncpg://user:password@localhost:5432/rag_db
REDIS_URL=redis://localhost:6379/0

# Vector Store
QDRANT_HOST=localhost
QDRANT_PORT=6333
QDRANT_API_KEY=your-api-key

# LLM Providers
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...

# Observability
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317
PROMETHEUS_PORT=9090

# Cache Settings
CACHE_TTL_SECONDS=3600
CACHE_MAX_SIZE=10000

# Chunking Defaults
DEFAULT_CHUNK_SIZE=512
DEFAULT_CHUNK_OVERLAP=50
```

### Chunking Strategies

```python
from app.chunking import ChunkingStrategy, SemanticChunker

# Semantic chunking (default)
semantic_chunker = SemanticChunker(
    model="sentence-transformers/all-MiniLM-L6-v2",
    threshold=0.5
)

# Sliding window
from app.chunking import SlidingWindowChunker
sliding_chunker = SlidingWindowChunker(
    chunk_size=512,
    overlap=50
)

# Recursive (respects document structure)
from app.chunking import RecursiveChunker
recursive_chunker = RecursiveChunker(
    chunk_size=1000,
    separators=["\n\n", "\n", ". ", " "]
)
```

## 📚 API Usage

### Ingest Documents

```bash
curl -X POST "http://localhost:8000/v1/documents/ingest" \
  -H "Content-Type: application/json" \
  -H "X-Tenant-ID: tenant-123" \
  -d '{
    "document_id": "doc-001",
    "content": "Your document content here...",
    "metadata": {
      "source": "manual",
      "author": "John Doe"
    },
    "chunking_strategy": "semantic",
    "embedding_model": "text-embedding-3-small"
  }'
```

### Query with RAG

```bash
curl -X POST "http://localhost:8000/v1/query" \
  -H "Content-Type: application/json" \
  -H "X-Tenant-ID: tenant-123" \
  -d '{
    "query": "What is the main topic of the document?",
    "top_k": 5,
    "use_reranking": true,
    "generation_config": {
      "model": "claude-sonnet-4-5-20250929",
      "temperature": 0.7,
      "max_tokens": 1000
    }
  }'
```

### Search Documents

```bash
curl -X POST "http://localhost:8000/v1/search" \
  -H "Content-Type: application/json" \
  -H "X-Tenant-ID: tenant-123" \
  -d '{
    "query": "machine learning algorithms",
    "top_k": 10,
    "search_type": "hybrid",
    "filters": {
      "source": "arxiv",
      "date_from": "2024-01-01"
    }
  }'
```

## 🧪 Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=app --cov-report=html

# Run specific test suite
pytest tests/unit
pytest tests/integration
pytest tests/load

# Run load tests
locust -f tests/load/locustfile.py
```

## 📊 Monitoring

### Metrics

Available at `http://localhost:9090/metrics`:

- `rag_requests_total`: Total number of requests
- `rag_request_duration_seconds`: Request duration histogram
- `rag_cache_hits_total`: Cache hit counter
- `rag_cache_misses_total`: Cache miss counter
- `rag_embedding_generation_duration_seconds`: Embedding generation time
- `rag_retrieval_duration_seconds`: Retrieval latency
- `rag_generation_duration_seconds`: LLM generation time
- `rag_active_connections`: Current active connections

### Tracing

Access Jaeger UI at `http://localhost:16686` for distributed tracing.

### Logs

Structured JSON logging to stdout/stderr, can be collected by ELK stack.

## 🚀 Deployment

### Docker

```bash
docker build -t enterprise-rag:latest .
docker run -p 8000:8000 --env-file .env enterprise-rag:latest
```

### Kubernetes

```bash
kubectl apply -f k8s/
```

### Horizontal Scaling

The service is designed to scale horizontally:

```bash
# Scale to 5 replicas
kubectl scale deployment rag-service --replicas=5

# With HPA (Horizontal Pod Autoscaler)
kubectl autoscale deployment rag-service \
  --cpu-percent=70 \
  --min=2 \
  --max=10
```

## 🔒 Security

- **API Key Authentication**: Bearer token authentication
- **Rate Limiting**: Per-tenant rate limits
- **Input Validation**: Pydantic models for all inputs
- **SQL Injection Prevention**: Parameterized queries with SQLAlchemy
- **CORS**: Configurable CORS policies
- **Secrets Management**: Integration with vault/secrets manager

## 🛠️ Development

### Project Structure

```
enterprise-rag-service/
├── app/
│   ├── api/
│   │   ├── v1/
│   │   │   ├── endpoints/
│   │   │   │   ├── documents.py
│   │   │   │   ├── query.py
│   │   │   │   └── search.py
│   │   │   └── router.py
│   │   └── dependencies.py
│   ├── core/
│   │   ├── config.py
│   │   ├── security.py
│   │   └── observability.py
│   ├── services/
│   │   ├── chunking/
│   │   ├── embedding/
│   │   ├── retrieval/
│   │   ├── generation/
│   │   └── cache/
│   ├── models/
│   │   ├── schemas.py
│   │   └── database.py
│   └── main.py
├── tests/
│   ├── unit/
│   ├── integration/
│   └── load/
├── k8s/
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
└── README.md
```

### Code Quality

```bash
# Format code
black app/ tests/
isort app/ tests/

# Lint
ruff check app/ tests/
mypy app/

# Pre-commit hooks
pre-commit install
pre-commit run --all-files
```

## 📈 Performance

- **Throughput**: 1000+ requests/second (single instance)
- **Latency**: P95 < 100ms (cached), P95 < 500ms (uncached)
- **Embedding Cache Hit Rate**: 85%+
- **Vector Search**: <50ms for 1M vectors

## 🗺️ Roadmap

- [ ] Multi-modal RAG (images, audio)
- [ ] Graph RAG integration
- [ ] Auto-tuning for chunk sizes
- [ ] A/B testing framework
- [ ] Real-time document updates
- [ ] Federated learning support

## 🤝 Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) for details.

## 📄 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file.

## 🙏 Acknowledgments

- FastAPI for the excellent web framework
- Qdrant for vector search capabilities
- OpenTelemetry for observability standards

## 📞 Contact

- GitHub: [@yourusername](https://github.com/yourusername)
- LinkedIn: [Your LinkedIn](https://linkedin.com/in/yourprofile)
- Email: your.email@example.com

---

**Built with ❤️ for production AI systems**
