"""FastAPI application entry point for Phase 0 foundation."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from backend.app.api.v1 import api_v1_router
from backend.app.core.config import get_settings
from backend.app.core.logging import configure_logging

logger = logging.getLogger(__name__)


class HealthResponse(BaseModel):
    """Liveness health check response."""

    status: str
    service: str
    version: str


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize structured logging on application startup."""
    settings = get_settings()
    configure_logging(settings.log_level)
    logger.info("Backend foundation initialized (%s)", settings.app_phase)
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Phase 0 backend foundation for the Source-Cited PDF Research Assistant.",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "OPTIONS"],
        allow_headers=["*"],
    )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error processing %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error"},
        )

    @application.get("/health", response_model=HealthResponse, tags=["health"], summary="Liveness check")
    async def health_check() -> HealthResponse:
        """Report actual application liveness."""
        return HealthResponse(
            status="ok",
            service=settings.app_name,
            version=settings.app_version,
        )

    application.include_router(api_v1_router)
    return application


app = create_app()
