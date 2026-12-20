"""SQLite-backed workspace-scoped conversation and message persistence service."""

import json
import re
import secrets
from datetime import UTC, datetime

from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.errors import (
    NotFoundPlatformError,
    PlatformError,
    PrivacyBoundaryError,
    ValidationPlatformError,
)
from backend.app.database.session import get_sqlite_session_factory, validate_workspace_id
from backend.app.models.conversation import ConversationMessageRecord, ConversationRecord
from backend.app.models.workspace import WorkspaceRecord
from backend.app.schemas.contracts import AnswerResponse, WorkspacePrivacyMode
from backend.app.schemas.conversation import (
    ConversationCreateRequest,
    ConversationDetailResponse,
    ConversationMessageCreateRequest,
    ConversationMessageResponse,
    ConversationSummary,
    MessageRole,
)
from backend.app.schemas.validators import validate_answer_response_invariants

CONVERSATION_ID_REGEX = re.compile(r"^conv_[a-zA-Z0-9_-]{8,60}$")


def validate_conversation_id(conversation_id: str) -> str:
    """Validate an opaque conversation identifier."""
    if (
        not conversation_id
        or "/" in conversation_id
        or "\\" in conversation_id
        or ".." in conversation_id
        or not CONVERSATION_ID_REGEX.fullmatch(conversation_id)
    ):
        raise ValidationPlatformError(
            "Invalid conversation identifier format.",
            error_code="INVALID_CONVERSATION_ID",
            status_code=422,
        )
    return conversation_id


def _to_summary(record: ConversationRecord) -> ConversationSummary:
    return ConversationSummary(
        conversation_id=record.conversation_id,
        workspace_id=record.workspace_id,
        title=record.title,
        created_at=record.created_at,
        updated_at=record.updated_at,
    )


def _to_message_response(record: ConversationMessageRecord) -> ConversationMessageResponse:
    role: MessageRole = "assistant" if record.role == "assistant" else "user"
    parsed_payload: AnswerResponse | None = None
    if record.answer_payload_json is not None:
        parsed_payload = AnswerResponse.model_validate(json.loads(record.answer_payload_json))
    return ConversationMessageResponse(
        message_id=record.message_id,
        conversation_id=record.conversation_id,
        role=role,
        content=record.content,
        answer_payload=parsed_payload,
        created_at=record.created_at,
    )


class SQLiteConversationService:
    """SQLite-backed service for workspace-scoped conversations and messages."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def _require_local_workspace(self, session: Session, workspace_id: str) -> WorkspaceRecord:
        safe_ws_id = validate_workspace_id(workspace_id)
        ws = session.get(WorkspaceRecord, safe_ws_id)
        if ws is None:
            raise NotFoundPlatformError(
                "Workspace not found.",
                error_code="WORKSPACE_NOT_FOUND",
            )
        privacy: WorkspacePrivacyMode = (
            "cloud_synced" if ws.privacy_mode == "cloud_synced" else "local_private"
        )
        if privacy != "local_private":
            raise PrivacyBoundaryError(
                "Only local_private workspaces are enabled.",
                error_code="CLOUD_SYNC_NOT_ENABLED",
            )
        return ws

    def _require_workspace_conversation(
        self,
        session: Session,
        workspace_id: str,
        conversation_id: str,
    ) -> ConversationRecord:
        ws = self._require_local_workspace(session, workspace_id)
        safe_conv_id = validate_conversation_id(conversation_id)
        record = session.get(ConversationRecord, safe_conv_id)
        if record is None or record.workspace_id != ws.workspace_id:
            raise NotFoundPlatformError(
                "Conversation not found in workspace.",
                error_code="CONVERSATION_NOT_FOUND",
            )
        return record

    def create_conversation(
        self,
        workspace_id: str,
        payload: ConversationCreateRequest,
    ) -> ConversationSummary:
        now = datetime.now(UTC)
        conversation_id = f"conv_{secrets.token_hex(12)}"
        with self._session_factory() as session:
            ws = self._require_local_workspace(session, workspace_id)
            record = ConversationRecord(
                conversation_id=conversation_id,
                workspace_id=ws.workspace_id,
                title=payload.title,
                created_at=now,
                updated_at=now,
            )
            try:
                session.add(record)
                session.commit()
                session.refresh(record)
                return _to_summary(record)
            except Exception as exc:
                session.rollback()
                raise PlatformError(
                    error_code="CONVERSATION_PERSISTENCE_FAILED",
                    message="Unable to persist conversation.",
                    status_code=500,
                ) from exc

    def list_conversations(self, workspace_id: str) -> list[ConversationSummary]:
        with self._session_factory() as session:
            ws = self._require_local_workspace(session, workspace_id)
            rows = session.scalars(
                select(ConversationRecord)
                .where(ConversationRecord.workspace_id == ws.workspace_id)
                .order_by(ConversationRecord.updated_at.desc(), ConversationRecord.created_at.desc())
            ).all()
            return [_to_summary(row) for row in rows]

    def get_conversation(
        self,
        workspace_id: str,
        conversation_id: str,
    ) -> ConversationDetailResponse:
        with self._session_factory() as session:
            conv = self._require_workspace_conversation(session, workspace_id, conversation_id)
            messages = session.scalars(
                select(ConversationMessageRecord)
                .where(ConversationMessageRecord.conversation_id == conv.conversation_id)
                .order_by(
                    ConversationMessageRecord.created_at.asc(),
                    ConversationMessageRecord.message_id.asc(),
                )
            ).all()
            return ConversationDetailResponse(
                conversation_id=conv.conversation_id,
                workspace_id=conv.workspace_id,
                title=conv.title,
                created_at=conv.created_at,
                updated_at=conv.updated_at,
                messages=[_to_message_response(msg) for msg in messages],
            )

    def add_message(
        self,
        workspace_id: str,
        conversation_id: str,
        payload: ConversationMessageCreateRequest,
    ) -> ConversationMessageResponse:
        if payload.role == "user" and payload.answer_payload is not None:
            raise ValidationPlatformError(
                "User messages must not include an answer_payload.",
                error_code="INVALID_MESSAGE_PAYLOAD",
            )
        now = datetime.now(UTC)
        message_id = f"msg_{secrets.token_hex(12)}"
        with self._session_factory() as session:
            conv = self._require_workspace_conversation(session, workspace_id, conversation_id)
            if payload.answer_payload is not None:
                if payload.answer_payload.workspace_id != conv.workspace_id:
                    raise ValidationPlatformError(
                        "Answer payload workspace_id does not match conversation workspace.",
                        error_code="ANSWER_WORKSPACE_MISMATCH",
                    )
                validate_answer_response_invariants(
                    payload.answer_payload,
                    authorized_evidence_ids={
                        citation.evidence.evidence_id for citation in payload.answer_payload.citations
                    },
                )
            payload_json = (
                json.dumps(payload.answer_payload.to_contract_dict())
                if payload.answer_payload is not None
                else None
            )
            msg = ConversationMessageRecord(
                message_id=message_id,
                conversation_id=conv.conversation_id,
                role=payload.role,
                content=payload.content,
                answer_payload_json=payload_json,
                created_at=now,
            )
            try:
                session.add(msg)
                session.execute(
                    update(ConversationRecord)
                    .where(
                        ConversationRecord.conversation_id == conv.conversation_id,
                        ConversationRecord.workspace_id == conv.workspace_id,
                    )
                    .values(updated_at=now)
                )
                session.commit()
                session.refresh(msg)
                return _to_message_response(msg)
            except Exception as exc:
                session.rollback()
                raise PlatformError(
                    error_code="CONVERSATION_PERSISTENCE_FAILED",
                    message="Unable to persist conversation message.",
                    status_code=500,
                ) from exc

    def delete_conversation(self, workspace_id: str, conversation_id: str) -> None:
        with self._session_factory() as session:
            conv = self._require_workspace_conversation(session, workspace_id, conversation_id)
            try:
                session.delete(conv)
                session.commit()
            except Exception as exc:
                session.rollback()
                raise PlatformError(
                    error_code="CONVERSATION_PERSISTENCE_FAILED",
                    message="Unable to delete conversation.",
                    status_code=500,
                ) from exc


def build_sqlite_conversation_service(sqlite_path: str) -> SQLiteConversationService:
    """Construct a SQLiteConversationService backed by SQLite."""
    return SQLiteConversationService(get_sqlite_session_factory(sqlite_path))
