# Quick Start Guide

Get the Enterprise RAG Service up and running in 5 minutes!

## Prerequisites

- Docker Desktop or Docker Engine + Docker Compose
- Python 3.11+ (for local development)
- OpenAI or Anthropic API key

## Quick Start with Docker Compose

### 1. Clone and Configure

```bash
git clone https://github.com/yourusername/enterprise-rag-service.git
cd enterprise-rag-service

# Copy and edit environment file
cp .env.example .env
```

Edit `.env` and add your API keys:
```bash
OPENAI_API_KEY=sk-your-key-here
ANTHROPIC_API_KEY=sk-ant-your-key-here
SECRET_KEY=change-this-to-a-random-32-char-string
```

### 2. Start All Services

```bash
# Start all services (PostgreSQL, Redis, Qdrant, RAG Service, Monitoring)
docker-compose up -d

# Check status
docker-compose ps
```

### 3. Verify Installation

```bash
# Check health
curl http://localhost:8000/health

# View API documentation
open http://localhost:8000/docs
```

## Test the Service

### Ingest a Document

```bash
curl -X POST "http://localhost:8000/v1/documents/ingest" \
  -H "Content-Type: application/json" \
  -H "X-Tenant-ID: demo" \
  -d '{
    "document_id": "demo-doc-1",
    "content": "Machine learning is a subset of artificial intelligence that enables systems to learn from data. Deep learning uses neural networks with multiple layers to process complex patterns.",
    "metadata": {
      "source": "demo",
      "topic": "AI"
    },
    "chunking_config": {
      "strategy": "semantic",
      "chunk_size": 512
    }
  }'
```

### Search Documents

```bash
curl -X POST "http://localhost:8000/v1/search" \
  -H "Content-Type: application/json" \
  -H "X-Tenant-ID: demo" \
  -d '{
    "query": "What is machine learning?",
    "top_k": 5,
    "search_type": "hybrid"
  }'
```

### RAG Query

```bash
curl -X POST "http://localhost:8000/v1/query" \
  -H "Content-Type: application/json" \
  -H "X-Tenant-ID: demo" \
  -d '{
    "query": "Explain machine learning and deep learning",
    "top_k": 3,
    "generation_config": {
      "model": "claude-sonnet-4-5-20250929",
      "temperature": 0.7,
      "max_tokens": 500
    }
  }'
```

## Access Monitoring

- **API Documentation**: http://localhost:8000/docs
- **Prometheus Metrics**: http://localhost:9091
- **Grafana Dashboards**: http://localhost:3000 (admin/admin)
- **Jaeger Tracing**: http://localhost:16686
- **Qdrant Dashboard**: http://localhost:6333/dashboard

## Python Client Example

```python
import asyncio
from examples.api_usage import RAGClient

async def main():
    client = RAGClient(base_url="http://localhost:8000", tenant_id="demo")
    
    # Health check
    health = await client.health_check()
    print(f"Service status: {health['status']}")
    
    # Ingest document
    result = await client.ingest_document(
        document_id="python-example",
        content="Your document content here...",
        metadata={"source": "python-client"}
    )
    print(f"Ingested {result['num_chunks']} chunks")
    
    # Query
    answer = await client.query(
        query="Your question here",
        top_k=5
    )
    print(f"Answer: {answer['answer']}")

asyncio.run(main())
```

## Development Setup

### Local Development (without Docker)

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Start only databases with Docker
docker-compose up -d postgres redis qdrant

# Run migrations (when implemented)
# alembic upgrade head

# Start development server
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Run Tests

```bash
# Install test dependencies
pip install pytest pytest-asyncio pytest-cov

# Run tests
pytest tests/ -v

# With coverage
pytest --cov=app --cov-report=html
```

## Production Deployment

### Kubernetes

```bash
# Apply configurations
kubectl apply -f k8s/

# Check deployment
kubectl get pods -n production

# Check service
kubectl get svc -n production
```

### Environment Variables

Key environment variables for production:

```bash
# Database
DATABASE_URL=postgresql+asyncpg://user:pass@host:5432/db
REDIS_URL=redis://host:6379/0
QDRANT_HOST=qdrant-service
QDRANT_PORT=6333

# API Keys
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...

# Security
SECRET_KEY=your-very-secret-key-min-32-chars

# Performance
API_WORKERS=4
MAX_CONCURRENT_REQUESTS=100

# Observability
ENABLE_METRICS=true
ENABLE_TRACING=true
LOG_LEVEL=INFO
```

## Common Issues

### Port Already in Use

```bash
# Find and kill process using port 8000
lsof -ti:8000 | xargs kill -9

# Or use different port
uvicorn app.main:app --port 8001
```

### Database Connection Error

```bash
# Check if PostgreSQL is running
docker-compose ps postgres

# View logs
docker-compose logs postgres

# Restart database
docker-compose restart postgres
```

### Cache Not Working

```bash
# Check Redis
docker-compose ps redis

# Test Redis connection
redis-cli -h localhost -p 6379 ping
```

## Next Steps

1. **Read the [Full Documentation](README.md)** for detailed information
2. **Explore [API Examples](examples/)** for more use cases
3. **Check [Contributing Guide](CONTRIBUTING.md)** to contribute
4. **Review [Architecture](README.md#architecture)** to understand the system

## Support

- GitHub Issues: [Report bugs or request features](https://github.com/yourusername/enterprise-rag-service/issues)
- Documentation: [Full README](README.md)
- Examples: [Code examples](examples/)

## Quick Reference

### Useful Commands

```bash
# View logs
docker-compose logs -f rag-service

# Restart service
docker-compose restart rag-service

# Stop all services
docker-compose down

# Remove volumes (clean slate)
docker-compose down -v

# Scale service
docker-compose up -d --scale rag-service=3

# View metrics
curl http://localhost:9090/metrics
```

Happy coding! 🚀
