"""Platform-internal Pydantic schemas for conversation and message persistence (P2-D-1)."""

from datetime import datetime
from typing import Literal

from pydantic import Field, field_validator, model_validator

from backend.app.schemas.contracts import AnswerResponse, ContractModel, ErrorResponse

MessageRole = Literal["user", "assistant"]
MAX_CONVERSATION_TITLE_LENGTH = 160
MAX_MESSAGE_CONTENT_LENGTH = 16000


class ConversationCreateRequest(ContractModel):
    """Request payload for creating a research conversation in a workspace."""

    title: str = Field(min_length=1, max_length=MAX_CONVERSATION_TITLE_LENGTH)

    @field_validator("title")
    @classmethod
    def validate_non_blank_title(cls, value: str) -> str:
        """Strip and reject whitespace-only conversation titles."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Conversation title must not be blank.")
        return cleaned


class ConversationMessageCreateRequest(ContractModel):
    """Request payload for appending a user or assistant message to a conversation."""

    role: MessageRole
    content: str = Field(min_length=1, max_length=MAX_MESSAGE_CONTENT_LENGTH)
    answer_payload: AnswerResponse | None = None

    @field_validator("content")
    @classmethod
    def validate_non_blank_content(cls, value: str) -> str:
        """Strip and reject whitespace-only message content."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Message content must not be blank.")
        return cleaned

    @model_validator(mode="after")
    def validate_role_answer_payload(self) -> "ConversationMessageCreateRequest":
        """Reject answer_payload on user messages."""
        if self.role == "user" and self.answer_payload is not None:
            raise ValueError("User messages must not include an answer_payload.")
        return self


class ConversationSummary(ContractModel):
    """Workspace-scoped conversation summary metadata."""

    conversation_id: str = Field(min_length=1)
    workspace_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    created_at: datetime
    updated_at: datetime


class ConversationMessageResponse(ContractModel):
    """Persisted conversation message record."""

    message_id: str = Field(min_length=1)
    conversation_id: str = Field(min_length=1)
    role: MessageRole
    content: str = Field(min_length=1)
    answer_payload: AnswerResponse | None = None
    created_at: datetime


class ConversationDetailResponse(ConversationSummary):
    """Conversation metadata with chronologically ordered messages."""

    messages: list[ConversationMessageResponse]


class ConversationListResponse(ContractModel):
    """List of workspace-scoped conversations."""

    conversations: list[ConversationSummary]
    total: int


class ConversationQuestionSubmitRequest(ContractModel):
    """HTTP request payload for submitting a user question to a conversation."""

    content: str = Field(min_length=1, max_length=MAX_MESSAGE_CONTENT_LENGTH)

    @field_validator("content")
    @classmethod
    def validate_non_blank_content(cls, value: str) -> str:
        """Strip and reject whitespace-only question content."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question content must not be blank.")
        return cleaned


class ConversationQuestionSubmitResponse(ContractModel):
    """Response after persisting a user question and checking QA availability."""

    user_message: ConversationMessageResponse
    assistant_message: ConversationMessageResponse | None = None
    qa_available: bool
    qa_error: ErrorResponse | None = None
