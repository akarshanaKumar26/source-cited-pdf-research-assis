"""FastAPI application entry point for Phase 1 platform foundation."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from backend.app.api.v1 import api_v1_router
from backend.app.core.config import get_settings
from backend.app.core.errors import PlatformError
from backend.app.core.logging import configure_logging
from backend.app.core.security import HostAndOriginMiddleware
from backend.app.core.session import get_local_session_store
from backend.app.database.session import dispose_all_sqlite_engines, get_sqlite_session_factory
from backend.app.repositories.extraction_repository import SQLiteExtractionRepository
from backend.app.schemas.contracts import ErrorResponse
from backend.app.services.index_manager import WorkspaceIndexManager
from worker.jobs.local_runner import LocalBackgroundJobRunner

logger = logging.getLogger(__name__)


class HealthResponse(BaseModel):
    """Liveness health check response."""

    status: str
    service: str
    version: str


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    """Initialize logging and background runner on startup; stop runner before DB disposal."""
    settings = get_settings()
    configure_logging(settings.log_level)
    session_factory = get_sqlite_session_factory(settings.local_sqlite_path)
    extraction_repo = SQLiteExtractionRepository(session_factory)
    index_manager = WorkspaceIndexManager(
        session_factory=session_factory,
        extraction_repo=extraction_repo,
        backend_factory=None,
    )
    runner = LocalBackgroundJobRunner(
        session_factory=session_factory,
        storage_root=settings.local_storage_dir,
        extraction_repo=extraction_repo,
        index_manager=index_manager,
    )
    recovered = runner.start()
    app_instance.state.index_manager = index_manager
    app_instance.state.job_runner = runner
    logger.info(
        "Backend initialized (%s, recovered_interrupted_jobs=%d)",
        settings.app_phase,
        recovered,
    )
    try:
        yield
    finally:
        runner.shutdown(timeout_seconds=10.0)
        index_manager.clear()
        dispose_all_sqlite_engines()
        get_local_session_store().clear()


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Phase 1 platform foundation for the Source-Cited PDF Research Assistant.",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )
    application.add_middleware(HostAndOriginMiddleware, settings=settings)

    @application.exception_handler(PlatformError)
    async def platform_error_handler(request: Request, exc: PlatformError) -> JSONResponse:
        request_id = request.headers.get("X-Request-ID")
        payload = exc.to_error_response(request_id=request_id)
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @application.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        request_id = request.headers.get("X-Request-ID")
        first_err = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(part) for part in first_err.get("loc", []))
        msg = first_err.get("msg", "Request validation failed")
        safe_message = f"{loc}: {msg}" if loc else msg
        payload = ErrorResponse(
            error_code="REQUEST_VALIDATION_ERROR",
            message=safe_message,
            request_id=request_id,
            retryable=False,
        )
        return JSONResponse(status_code=422, content=payload.model_dump())

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error processing %s %s", request.method, request.url.path)
        request_id = request.headers.get("X-Request-ID")
        payload = ErrorResponse(
            error_code="INTERNAL_SERVER_ERROR",
            message="An unexpected internal error occurred.",
            request_id=request_id,
            retryable=False,
        )
        return JSONResponse(status_code=500, content=payload.model_dump())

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
