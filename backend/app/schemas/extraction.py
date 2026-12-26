"""Platform Pydantic models matching canonical v1.0.0 PageExtraction and TextChunk schemas."""

from pydantic import Field, model_validator

from backend.app.schemas.contracts import ContractModel, ContractVersion


class PersistedPageExtraction(ContractModel):
    """Canonical PageExtraction (v1.0.0) without lossy transformation."""

    contract_version: ContractVersion = "1.0.0"
    document_id: str = Field(min_length=1)
    document_version: int = Field(ge=1)
    page_number: int = Field(ge=1)
    raw_text: str
    normalized_text: str
    extractor_name: str = Field(min_length=1)
    extractor_version: str = Field(min_length=1)
    is_empty_text: bool
    suspected_scanned: bool
    char_count: int = Field(ge=0)


class PersistedTextChunk(ContractModel):
    """Canonical TextChunk (v1.0.0) preserving deterministic offsets and metadata."""

    contract_version: ContractVersion = "1.0.0"
    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    document_version: int = Field(ge=1)
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)
    token_count: int = Field(ge=0)
    tokenizer_id: str = Field(min_length=1)
    chunking_config_id: str = Field(min_length=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_offsets(self) -> "PersistedTextChunk":
        """Enforce canonical offset ordering char_end >= char_start."""
        if self.char_end < self.char_start:
            raise ValueError("char_end must be greater than or equal to char_start.")
        return self
