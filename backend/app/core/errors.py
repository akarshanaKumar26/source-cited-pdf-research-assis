"""Structured platform error hierarchy mapped to the v1.0.0 ErrorResponse contract."""

from backend.app.schemas.contracts import ErrorResponse


class PlatformError(Exception):
    """Base application exception yielding a safe, contract-conforming ErrorResponse."""

    def __init__(
        self,
        *,
        error_code: str,
        message: str,
        status_code: int = 400,
        retryable: bool = False,
        request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.status_code = status_code
        self.retryable = retryable
        self.request_id = request_id

    def to_error_response(self, request_id: str | None = None) -> ErrorResponse:
        """Convert to a user-safe ErrorResponse without internal paths or stack traces."""
        return ErrorResponse(
            contract_version="1.0.0",
            error_code=self.error_code,
            message=self.message,
            request_id=request_id or self.request_id,
            retryable=self.retryable,
        )


class ValidationPlatformError(PlatformError):
    """Raised when request payloads or contract invariants fail validation."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "VALIDATION_ERROR",
        status_code: int = 422,
        request_id: str | None = None,
    ) -> None:
        super().__init__(
            error_code=error_code,
            message=message,
            status_code=status_code,
            retryable=False,
            request_id=request_id,
        )


class PrivacyBoundaryError(PlatformError):
    """Raised when an operation violates local_private or cloud_synced privacy rules."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "PRIVACY_BOUNDARY_VIOLATION",
        request_id: str | None = None,
    ) -> None:
        super().__init__(
            error_code=error_code,
            message=message,
            status_code=403,
            retryable=False,
            request_id=request_id,
        )


class ProviderUnavailableError(PlatformError):
    """Raised when the configured intelligence or storage provider is unavailable."""

    def __init__(
        self,
        message: str = "Intelligence provider is not configured or unavailable.",
        *,
        error_code: str = "INTELLIGENCE_PROVIDER_UNAVAILABLE",
        retryable: bool = True,
        request_id: str | None = None,
    ) -> None:
        super().__init__(
            error_code=error_code,
            message=message,
            status_code=503,
            retryable=retryable,
            request_id=request_id,
        )


class NotFoundPlatformError(PlatformError):
    """Raised when a requested resource does not exist."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "RESOURCE_NOT_FOUND",
        request_id: str | None = None,
    ) -> None:
        super().__init__(
            error_code=error_code,
            message=message,
            status_code=404,
            retryable=False,
            request_id=request_id,
        )


class ConflictPlatformError(PlatformError):
    """Raised on invalid state transitions or version conflicts."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "STATE_CONFLICT",
        request_id: str | None = None,
    ) -> None:
        super().__init__(
            error_code=error_code,
            message=message,
            status_code=409,
            retryable=False,
            request_id=request_id,
        )
