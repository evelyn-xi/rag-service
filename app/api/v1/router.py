"""API v1 router."""

from fastapi import APIRouter

from app.api.v1.endpoints import documents, query, search

api_router = APIRouter()

# Include endpoint routers
api_router.include_router(
    documents.router,
    prefix="/documents",
    tags=["documents"],
)

api_router.include_router(
    query.router,
    prefix="/query",
    tags=["query"],
)

api_router.include_router(
    search.router,
    prefix="/search",
    tags=["search"],
)
