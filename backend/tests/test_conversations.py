"""Focused tests for P2-D-1 SQLite conversation and message persistence."""

from pathlib import Path

import pytest
from pydantic import ValidationError as PydanticValidationError
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.core.errors import NotFoundPlatformError, PlatformError, ValidationPlatformError
from backend.app.database.session import get_sqlite_session_factory
from backend.app.models.conversation import ConversationMessageRecord
from backend.app.schemas.contracts import (
    AnswerResponse,
    LatencyMs,
    ModelMetadata,
)
from backend.app.schemas.conversation import (
    MAX_MESSAGE_CONTENT_LENGTH,
    ConversationCreateRequest,
    ConversationMessageCreateRequest,
)
from backend.app.schemas.workspace import WorkspaceCreateRequest
from backend.app.services.conversation_service import build_sqlite_conversation_service
from backend.app.services.workspace_service import build_sqlite_workspace_service


def _setup_services(tmp_path: Path):
    db_path = str(tmp_path / "metadata.db")
    storage_root = str(tmp_path / "storage")
    ws_service = build_sqlite_workspace_service(db_path, storage_root)
    conv_service = build_sqlite_conversation_service(db_path)
    return ws_service, conv_service, db_path


def _sample_answer(ws_id: str) -> AnswerResponse:
    return AnswerResponse(
        query_id="q_conv_1",
        workspace_id=ws_id,
        privacy_mode="local_private",
        answer_outcome="abstained",
        abstained=True,
        abstention_reason="insufficient_evidence",
        abstention_detail="Synthetic test payload.",
        answer_text="",
        retained_claims=[],
        verifications=[],
        citations=[],
        model_metadata=ModelMetadata(
            generator_model_id="test-gen",
            verifier_model_id="test-ver",
            embedding_model_id="test-emb",
            prompt_version="v1",
        ),
        latency_ms=LatencyMs(retrieval_ms=0, generation_ms=0, verification_ms=0, total_ms=0),
    )


def test_conversation_crud_messages_and_timestamps(tmp_path: Path) -> None:
    """Verify conversation creation, listing, retrieval, messages, and updated_at bump."""
    ws_service, conv_service, _ = _setup_services(tmp_path)
    ws = ws_service.create_workspace(WorkspaceCreateRequest(name="Research WS"))

    conv = conv_service.create_conversation(
        ws.workspace_id,
        ConversationCreateRequest(title="  Paper Discussion  "),
    )
    assert conv.conversation_id.startswith("conv_")
    assert conv.workspace_id == ws.workspace_id
    assert conv.title == "Paper Discussion"

    listed = conv_service.list_conversations(ws.workspace_id)
    assert len(listed) == 1
    assert listed[0].conversation_id == conv.conversation_id

    user_msg = conv_service.add_message(
        ws.workspace_id,
        conv.conversation_id,
        ConversationMessageCreateRequest(role="user", content="What is the main claim?"),
    )
    assert user_msg.message_id.startswith("msg_")
    assert user_msg.role == "user"

    ans_payload = _sample_answer(ws.workspace_id)
    assistant_msg = conv_service.add_message(
        ws.workspace_id,
        conv.conversation_id,
        ConversationMessageCreateRequest(
            role="assistant",
            content="Insufficient evidence to answer.",
            answer_payload=ans_payload,
        ),
    )
    assert assistant_msg.role == "assistant"
    assert assistant_msg.answer_payload is not None
    assert assistant_msg.answer_payload.abstained is True

    detail = conv_service.get_conversation(ws.workspace_id, conv.conversation_id)
    assert len(detail.messages) == 2
    assert [m.role for m in detail.messages] == ["user", "assistant"]
    assert detail.updated_at >= conv.updated_at


def test_conversation_schema_rejects_invalid_roles_and_content(tmp_path: Path) -> None:
    """Reject invalid roles, blank/empty content, and overlong content."""
    with pytest.raises(PydanticValidationError):
        ConversationMessageCreateRequest(role="system", content="Not allowed")  # type: ignore[arg-type]

    with pytest.raises(PydanticValidationError):
        ConversationMessageCreateRequest(role="user", content="   ")

    with pytest.raises(PydanticValidationError):
        ConversationMessageCreateRequest(
            role="user",
            content="x" * (MAX_MESSAGE_CONTENT_LENGTH + 1),
        )

    with pytest.raises(PydanticValidationError):
        ConversationCreateRequest(title="   ")


def test_cross_workspace_isolation_and_not_found_errors(tmp_path: Path) -> None:
    """Enforce workspace ownership and consistent 404/422 errors."""
    ws_service, conv_service, _ = _setup_services(tmp_path)
    ws1 = ws_service.create_workspace(WorkspaceCreateRequest(name="WS 1"))
    ws2 = ws_service.create_workspace(WorkspaceCreateRequest(name="WS 2"))

    conv1 = conv_service.create_conversation(
        ws1.workspace_id, ConversationCreateRequest(title="WS1 Conv")
    )

    # Cross-workspace read/write/delete must fail with 404
    with pytest.raises(NotFoundPlatformError) as exc_get:
        conv_service.get_conversation(ws2.workspace_id, conv1.conversation_id)
    assert exc_get.value.error_code == "CONVERSATION_NOT_FOUND"

    with pytest.raises(NotFoundPlatformError):
        conv_service.add_message(
            ws2.workspace_id,
            conv1.conversation_id,
            ConversationMessageCreateRequest(role="user", content="Cross-tenant write"),
        )

    with pytest.raises(NotFoundPlatformError):
        conv_service.delete_conversation(ws2.workspace_id, conv1.conversation_id)

    # Nonexistent workspace & nonexistent conversation
    with pytest.raises(NotFoundPlatformError) as exc_ws:
        conv_service.list_conversations("ws_0000000000000000")
    assert exc_ws.value.error_code == "WORKSPACE_NOT_FOUND"

    with pytest.raises(NotFoundPlatformError):
        conv_service.get_conversation(ws1.workspace_id, "conv_0000000000000000")

    with pytest.raises(ValidationPlatformError):
        conv_service.get_conversation(ws1.workspace_id, "../bad_conv")


def test_conversation_deletion_cascades_and_leaves_no_orphans(tmp_path: Path) -> None:
    """Deleting a conversation removes all associated messages cleanly."""
    ws_service, conv_service, db_path = _setup_services(tmp_path)
    ws = ws_service.create_workspace(WorkspaceCreateRequest(name="Cascade WS"))
    conv = conv_service.create_conversation(
        ws.workspace_id, ConversationCreateRequest(title="Delete Me")
    )
    conv_service.add_message(
        ws.workspace_id,
        conv.conversation_id,
        ConversationMessageCreateRequest(role="user", content="Msg 1"),
    )
    conv_service.add_message(
        ws.workspace_id,
        conv.conversation_id,
        ConversationMessageCreateRequest(role="assistant", content="Msg 2"),
    )

    conv_service.delete_conversation(ws.workspace_id, conv.conversation_id)

    with pytest.raises(NotFoundPlatformError):
        conv_service.get_conversation(ws.workspace_id, conv.conversation_id)

    session_factory = get_sqlite_session_factory(db_path)
    with session_factory() as session:
        count = session.scalar(select(func.count()).select_from(ConversationMessageRecord))
        assert count == 0


def test_transaction_rollback_and_unique_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failed message commit rolls back cleanly; multiple records never collide on IDs."""
    ws_service, conv_service, _ = _setup_services(tmp_path)
    ws = ws_service.create_workspace(WorkspaceCreateRequest(name="Rollback WS"))
    conv = conv_service.create_conversation(
        ws.workspace_id, ConversationCreateRequest(title="TX Test")
    )

    # Multiple conversations and messages have unique IDs
    conv_ids = {
        conv_service.create_conversation(
            ws.workspace_id, ConversationCreateRequest(title=f"C{i}")
        ).conversation_id
        for i in range(5)
    }
    assert len(conv_ids) == 5

    msg_ids = {
        conv_service.add_message(
            ws.workspace_id,
            conv.conversation_id,
            ConversationMessageCreateRequest(role="user", content=f"M{i}"),
        ).message_id
        for i in range(5)
    }
    assert len(msg_ids) == 5

    # Simulate commit failure on add_message
    def _failing_commit(self):
        raise RuntimeError("Simulated SQLite failure")

    monkeypatch.setattr(Session, "commit", _failing_commit)
    with pytest.raises(PlatformError) as exc_info:
        conv_service.add_message(
            ws.workspace_id,
            conv.conversation_id,
            ConversationMessageCreateRequest(role="user", content="Should roll back"),
        )
    assert exc_info.value.error_code == "CONVERSATION_PERSISTENCE_FAILED"

    monkeypatch.undo()
    detail = conv_service.get_conversation(ws.workspace_id, conv.conversation_id)
    assert len(detail.messages) == 5
