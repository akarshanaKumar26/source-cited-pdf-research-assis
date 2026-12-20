"""Explicit domain exceptions for the intelligence package."""


class IntelligenceError(Exception):
    """Base exception for all intelligence pipeline errors."""

    def __init__(self, error_code: str, message: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.retryable = retryable


class NotImplementedCapabilityError(IntelligenceError):
    """Raised when an unimplemented pipeline capability is invoked."""

    def __init__(self, capability: str) -> None:
        super().__init__(
            error_code="CAPABILITY_NOT_IMPLEMENTED",
            message=f"Intelligence capability '{capability}' is not implemented in Phase 1.",
            retryable=False,
        )


class ContractValidationError(IntelligenceError):
    """Raised when a contract schema or runtime invariant check fails."""

    def __init__(self, message: str) -> None:
        super().__init__(
            error_code="CONTRACT_VALIDATION_FAILED",
            message=message,
            retryable=False,
        )


class InvalidEvidenceReferenceError(ContractValidationError):
    """Raised when a citation or claim references missing or unauthorized evidence."""


class ProviderUnavailableError(IntelligenceError):
    """Raised when a model or embedding provider cannot be reached or fails."""

    def __init__(self, provider_name: str, detail: str = "Provider unavailable") -> None:
        super().__init__(
            error_code="PROVIDER_UNAVAILABLE",
            message=f"{provider_name}: {detail}",
            retryable=True,
        )


class ExtractionError(IntelligenceError):
    """Raised when PDF extraction fails (encrypted, malformed, or unsupported)."""

    def __init__(self, message: str) -> None:
        super().__init__(
            error_code="PDF_EXTRACTION_FAILED",
            message=message,
            retryable=False,
        )
