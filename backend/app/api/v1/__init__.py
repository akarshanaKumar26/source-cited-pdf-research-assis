"""API v1 router aggregation."""

from fastapi import APIRouter

from backend.app.api.v1.status import router as status_router

api_v1_router = APIRouter(prefix="/api/v1")
api_v1_router.include_router(status_router)
