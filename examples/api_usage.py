"""
Example usage of Enterprise RAG Service API.

This script demonstrates how to use the RAG service for document ingestion,
search, and query with generation.
"""

import asyncio
import httpx
from typing import Dict, Any


class RAGClient:
    """Client for interacting with RAG service."""

    def __init__(self, base_url: str = "http://localhost:8000", tenant_id: str = "default"):
        self.base_url = base_url
        self.tenant_id = tenant_id
        self.headers = {
            "X-Tenant-ID": tenant_id,
            "Content-Type": "application/json",
        }

    async def ingest_document(
        self,
        document_id: str,
        content: str,
        metadata: Dict[str, Any] = None,
        chunking_strategy: str = "semantic",
        chunk_size: int = 512,
    ) -> Dict[str, Any]:
        """Ingest a document into the RAG system."""
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.base_url}/v1/documents/ingest",
                headers=self.headers,
                json={
                    "document_id": document_id,
                    "content": content,
                    "metadata": metadata or {},
                    "chunking_config": {
                        "strategy": chunking_strategy,
                        "chunk_size": chunk_size,
                        "chunk_overlap": 50,
                    },
                    "embedding_config": {
                        "model": "text-embedding-3-small",
                    },
                },
                timeout=60.0,
            )
            response.raise_for_status()
            return response.json()

    async def search(
        self,
        query: str,
        top_k: int = 5,
        search_type: str = "hybrid",
        use_reranking: bool = True,
    ) -> Dict[str, Any]:
        """Search for relevant documents."""
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.base_url}/v1/search",
                headers=self.headers,
                json={
                    "query": query,
                    "top_k": top_k,
                    "search_type": search_type,
                    "use_reranking": use_reranking,
                    "threshold": 0.7,
                },
                timeout=30.0,
            )
            response.raise_for_status()
            return response.json()

    async def query(
        self,
        query: str,
        top_k: int = 5,
        model: str = "claude-sonnet-4-5-20250929",
        temperature: float = 0.7,
    ) -> Dict[str, Any]:
        """Perform RAG query with generation."""
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.base_url}/v1/query",
                headers=self.headers,
                json={
                    "query": query,
                    "top_k": top_k,
                    "search_type": "hybrid",
                    "use_reranking": True,
                    "generation_config": {
                        "model": model,
                        "temperature": temperature,
                        "max_tokens": 1000,
                    },
                },
                timeout=60.0,
            )
            response.raise_for_status()
            return response.json()

    async def health_check(self) -> Dict[str, Any]:
        """Check service health."""
        async with httpx.AsyncClient() as client:
            response = await client.get(f"{self.base_url}/health")
            response.raise_for_status()
            return response.json()


async def main():
    """Example usage of RAG client."""
    # Initialize client
    client = RAGClient(base_url="http://localhost:8000", tenant_id="example-tenant")

    # Check health
    print("Checking service health...")
    health = await client.health_check()
    print(f"Health: {health}\n")

    # Ingest a document
    print("Ingesting document...")
    doc_content = """
    Machine learning is a subset of artificial intelligence that enables systems to learn
    and improve from experience without being explicitly programmed. It focuses on the
    development of computer programs that can access data and use it to learn for themselves.
    
    The process of learning begins with observations or data, such as examples, direct
    experience, or instruction, in order to look for patterns in data and make better
    decisions in the future based on the examples that we provide.
    
    There are three main types of machine learning: supervised learning, unsupervised learning,
    and reinforcement learning. Each has its own applications and use cases.
    """

    ingest_result = await client.ingest_document(
        document_id="ml-intro-001",
        content=doc_content,
        metadata={
            "source": "educational",
            "topic": "machine-learning",
            "author": "Example Author",
        },
        chunking_strategy="semantic",
        chunk_size=512,
    )
    print(f"Ingestion result: {ingest_result}\n")

    # Search for relevant content
    print("Searching for relevant content...")
    search_results = await client.search(
        query="What are the types of machine learning?",
        top_k=5,
        search_type="hybrid",
        use_reranking=True,
    )
    print(f"Search results: {search_results}\n")

    # Perform RAG query
    print("Performing RAG query...")
    query_result = await client.query(
        query="Explain the main types of machine learning and their differences.",
        top_k=5,
        model="claude-sonnet-4-5-20250929",
        temperature=0.7,
    )
    print(f"Query result:")
    print(f"Answer: {query_result['answer']}")
    print(f"Sources: {len(query_result['sources'])} chunks")
    print(f"Retrieval time: {query_result['retrieval_duration_ms']:.2f}ms")
    print(f"Generation time: {query_result['generation_duration_ms']:.2f}ms")
    print(f"Total time: {query_result['total_duration_ms']:.2f}ms")


if __name__ == "__main__":
    asyncio.run(main())
