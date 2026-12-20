"""Server-side Host and Origin validation middleware for local companion protection."""

import os

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response

from backend.app.core.config import Settings
from backend.app.schemas.contracts import ErrorResponse
from local_runtime.service.boundary import is_allowed_host_header, is_allowed_local_origin

STATE_CHANGING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def _forbidden_response(
    *,
    error_code: str,
    message: str,
    request_id: str | None,
) -> JSONResponse:
    payload = ErrorResponse(
        error_code=error_code,
        message=message,
        request_id=request_id,
        retryable=False,
    )
    return JSONResponse(status_code=403, content=payload.model_dump())


class HostAndOriginMiddleware(BaseHTTPMiddleware):
    """Enforce loopback Host header and trusted Origin on state-changing requests."""

    def __init__(self, app, settings: Settings) -> None:
        super().__init__(app)
        self._settings = settings

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        request_id = request.headers.get("X-Request-ID")
        allow_testserver = (
            self._settings.app_env.lower() in {"test", "testing"}
            or "PYTEST_CURRENT_TEST" in os.environ
        )
        host_header = request.headers.get("host")

        if not is_allowed_host_header(host_header, allow_testserver=allow_testserver):
            return _forbidden_response(
                error_code="UNTRUSTED_HOST",
                message="Request Host header is not permitted for the local runtime.",
                request_id=request_id,
            )

        if request.method.upper() in STATE_CHANGING_METHODS:
            origin = request.headers.get("origin")
            if origin is not None:
                if not is_allowed_local_origin(origin, self._settings.cors_origin_list):
                    return _forbidden_response(
                        error_code="UNTRUSTED_ORIGIN",
                        message="Request Origin is not permitted.",
                        request_id=request_id,
                    )
            else:
                # Non-browser local clients omit Origin; reject explicit cross-site fetch metadata.
                sec_fetch_site = (request.headers.get("sec-fetch-site") or "").lower()
                if sec_fetch_site == "cross-site":
                    return _forbidden_response(
                        error_code="UNTRUSTED_ORIGIN",
                        message="Cross-site request without permitted Origin is rejected.",
                        request_id=request_id,
                    )

        return await call_next(request)
