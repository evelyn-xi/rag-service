"""Search endpoint for vector similarity search."""

import time
from typing import Annotated

from fastapi import APIRouter, Depends, Header
from loguru import logger

from app.core.observability import ObservabilityContext, prom_metrics
from app.models.schemas import SearchRequest, SearchResponse, SearchResult
from app.services.cache.cache_manager import cache_manager
from app.services.embedding.embedding_service import EmbeddingService

router = APIRouter()

# Initialize services
embedding_service = EmbeddingService(cache_manager=cache_manager)


async def get_tenant_id(
    x_tenant_id: Annotated[str, Header()] = "default"
) -> str:
    """Extract tenant ID from header."""
    return x_tenant_id


@router.post("", response_model=SearchResponse)
async def search_documents(
    request: SearchRequest,
    tenant_id: str = Depends(get_tenant_id),
):
    """
    Search for relevant documents using vector similarity.
    
    This endpoint:
    1. Generates embedding for the search query
    2. Performs vector similarity search
    3. Optionally combines with sparse retrieval (BM25)
    4. Applies filters and threshold
    5. Returns ranked results
    """
    with ObservabilityContext(
        "search_documents",
        {
            "tenant_id": tenant_id,
            "query_length": len(request.query),
            "top_k": request.top_k,
            "search_type": request.search_type.value,
        },
    ) as ctx:
        start_time = time.time()
        cache_hit = False
        
        # Check cache
        cache_key = cache_manager.generate_query_key(
            query=request.query,
            filters={
                "search_type": request.search_type.value,
                "top_k": request.top_k,
                "threshold": request.threshold,
                **(request.filters.model_dump() if request.filters else {}),
            },
        )
        
        cached_result = await cache_manager.get(cache_key)
        if cached_result:
            cache_hit = True
            prom_metrics.cache_hits.labels(cache_type="search").inc()
            logger.info(f"Search cache hit for: {request.query[:50]}")
            
            return SearchResponse(**cached_result, cache_hit=True)
        
        prom_metrics.cache_misses.labels(cache_type="search").inc()
        
        # Generate query embedding
        query_embedding = await embedding_service.generate_embedding(
            text=request.query,
            model="text-embedding-3-small",
        )
        
        ctx.add_event("query_embedded")
        
        # Perform search
        # In production, this would:
        # 1. Search Qdrant with query vector
        # 2. Apply filters from request
        # 3. Apply similarity threshold
        # 4. Combine with BM25 if hybrid search
        # 5. Rerank if requested
        
        # Placeholder: mock search results
        results = []
        
        # Example of what Qdrant search would look like:
        # search_result = await qdrant_client.search(
        #     collection_name=f"{tenant_id}_embeddings",
        #     query_vector=query_embedding,
        #     limit=request.top_k,
        #     score_threshold=request.threshold,
        #     query_filter=build_qdrant_filter(request.filters),
        # )
        # 
        # results = [
        #     SearchResult(
        #         chunk_id=UUID(point.payload["chunk_id"]),
        #         document_id=UUID(point.payload["document_id"]),
        #         score=point.score,
        #         content=point.payload["content"],
        #         metadata=point.payload.get("metadata", {}),
        #     )
        #     for point in search_result
        # ]
        
        total_duration = (time.time() - start_time) * 1000
        
        prom_metrics.retrieval_duration.labels(
            search_type=request.search_type.value
        ).observe(total_duration / 1000)
        
        prom_metrics.documents_retrieved.labels(
            search_type=request.search_type.value
        ).observe(len(results))
        
        response = SearchResponse(
            results=results,
            total=len(results),
            query=request.query,
            search_type=request.search_type.value,
            duration_ms=total_duration,
            cache_hit=cache_hit,
        )
        
        # Cache result
        await cache_manager.set(
            cache_key,
            response.model_dump(exclude={"cache_hit"}),
            ttl=300,  # 5 minutes
        )
        
        logger.info(
            f"Search completed in {total_duration:.2f}ms, "
            f"found {len(results)} results"
        )
        
        return response
